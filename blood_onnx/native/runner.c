#include <onnxruntime/onnxruntime_c_api.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OK, FAILED };
enum { MODEL_INPUT, MODEL_OUTPUT, RUN_OUTPUT };
enum { CPU_DEVICE = -1 };

typedef struct {
  uint64_t name_bytes;
  uint64_t rank;
  uint64_t data_bytes;
  int32_t element_type;
} TensorDetails;

typedef struct {
  const OrtApi *api;
  OrtEnv *env;
  OrtSession *session;
  OrtAllocator *allocator;
  size_t input_count;
  size_t output_count;
  char **input_names;
  char **output_names;
  OrtValue **inputs;
  OrtValue **outputs;
} Runner;

static int report(uint8_t *error, size_t capacity, const char *message) {
  if (capacity > 0) {
    snprintf((char *)error, capacity, "%s", message);
  }
  return FAILED;
}

static int check(const OrtApi *api, OrtStatus *status, uint8_t *error,
                 size_t capacity) {
  if (status == NULL) {
    return OK;
  }
  report(error, capacity, api->GetErrorMessage(status));
  api->ReleaseStatus(status);
  return FAILED;
}

static Runner *runner_at(uint64_t handle) {
  return (Runner *)(uintptr_t)handle;
}

static void release_tensors(Runner *runner, OrtValue **values, size_t count) {
  if (values == NULL) {
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    if (values[i] != NULL) {
      runner->api->ReleaseValue(values[i]);
    }
  }
  free(values);
}

static void release_names(Runner *runner, char **names, size_t count) {
  if (names == NULL) {
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    if (names[i] != NULL) {
      runner->allocator->Free(runner->allocator, names[i]);
    }
  }
  free(names);
}

void blood_onnx_close(uint64_t handle) {
  Runner *runner = runner_at(handle);
  release_tensors(runner, runner->inputs, runner->input_count);
  release_tensors(runner, runner->outputs, runner->output_count);
  release_names(runner, runner->input_names, runner->input_count);
  release_names(runner, runner->output_names, runner->output_count);
  if (runner->session != NULL) {
    runner->api->ReleaseSession(runner->session);
  }
  if (runner->env != NULL) {
    runner->api->ReleaseEnv(runner->env);
  }
  free(runner);
}

static int configure_cuda(const OrtApi *api, OrtSessionOptions *options,
                          int32_t device, uint8_t *error, size_t capacity) {
  OrtCUDAProviderOptionsV2 *cuda = NULL;
  int status =
      check(api, api->CreateCUDAProviderOptions(&cuda), error, capacity);
  if (status != OK) {
    return status;
  }

  char device_text[sizeof("-2147483648")];
  snprintf(device_text, sizeof(device_text), "%d", device);
  const char *keys[] = {"device_id"};
  const char *values[] = {device_text};
  status = check(api, api->UpdateCUDAProviderOptions(cuda, keys, values, 1),
                 error, capacity);
  if (status == OK) {
    status = check(
        api, api->SessionOptionsAppendExecutionProvider_CUDA_V2(options, cuda),
        error, capacity);
  }
  api->ReleaseCUDAProviderOptions(cuda);
  return status;
}

static int setup_ports(Runner *runner, int output, uint8_t *error,
                       size_t capacity) {
  const OrtApi *api = runner->api;
  size_t *count = output ? &runner->output_count : &runner->input_count;
  char ***names = output ? &runner->output_names : &runner->input_names;
  OrtValue ***values = output ? &runner->outputs : &runner->inputs;
  OrtStatus *status = output
                          ? api->SessionGetOutputCount(runner->session, count)
                          : api->SessionGetInputCount(runner->session, count);
  if (check(api, status, error, capacity) != OK) {
    return FAILED;
  }

  // Empty input lists are valid for constant graphs.
  size_t slots = *count == 0 ? 1 : *count;
  *names = calloc(slots, sizeof(**names));
  *values = calloc(slots, sizeof(**values));
  if (*names == NULL || *values == NULL) {
    return report(error, capacity, "cannot allocate model tensor slots");
  }

  for (size_t i = 0; i < *count; ++i) {
    status = output ? api->SessionGetOutputName(runner->session, i,
                                                runner->allocator, &(*names)[i])
                    : api->SessionGetInputName(runner->session, i,
                                               runner->allocator, &(*names)[i]);
    if (check(api, status, error, capacity) != OK) {
      return FAILED;
    }
  }
  return OK;
}

static int initialize(Runner *runner, const char *path, int32_t device,
                      int32_t threads, uint8_t cuda_only, uint8_t *error,
                      size_t capacity) {
  const OrtApi *api = runner->api;
  OrtSessionOptions *options = NULL;
  if (check(
          api,
          api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "blood-onnx", &runner->env),
          error, capacity) != OK ||
      check(api, api->CreateSessionOptions(&options), error, capacity) != OK) {
    return FAILED;
  }
  int status =
      check(api, api->SetIntraOpNumThreads(options, threads), error, capacity);
  if (status == OK && device != CPU_DEVICE) {
    status = configure_cuda(api, options, device, error, capacity);
  }
  if (status == OK && cuda_only != 0) {
    status = check(api,
                   api->AddSessionConfigEntry(
                       options, "session.disable_cpu_ep_fallback", "1"),
                   error, capacity);
  }
  if (status == OK) {
    status = check(
        api, api->CreateSession(runner->env, path, options, &runner->session),
        error, capacity);
  }
  api->ReleaseSessionOptions(options);
  if (status != OK ||
      check(api, api->GetAllocatorWithDefaultOptions(&runner->allocator), error,
            capacity) != OK ||
      setup_ports(runner, 0, error, capacity) != OK ||
      setup_ports(runner, 1, error, capacity) != OK) {
    return FAILED;
  }
  return OK;
}

int32_t blood_onnx_open(const uint8_t *path, size_t path_len, int32_t device,
                        int32_t threads, uint8_t cuda_only, uint64_t *handle,
                        uint8_t *error, size_t capacity) {
  if (path_len == 0 || path_len == SIZE_MAX ||
      memchr(path, 0, path_len) != NULL) {
    return report(error, capacity, "invalid model path");
  }
  if (device < CPU_DEVICE || threads < 0 ||
      (cuda_only != 0 && device == CPU_DEVICE)) {
    return report(error, capacity, "invalid device or thread count");
  }
  const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (api == NULL) {
    return report(error, capacity, "ONNX Runtime API version is unavailable");
  }
  char *path_text = malloc(path_len + 1);
  Runner *runner = calloc(1, sizeof(*runner));
  if (path_text == NULL || runner == NULL) {
    free(path_text);
    free(runner);
    return report(error, capacity, "cannot allocate inference session");
  }
  memcpy(path_text, path, path_len);
  path_text[path_len] = '\0';
  runner->api = api;
  int status = initialize(runner, path_text, device, threads, cuda_only, error,
                          capacity);
  free(path_text);
  if (status != OK) {
    blood_onnx_close((uint64_t)(uintptr_t)runner);
    return status;
  }
  *handle = (uint64_t)(uintptr_t)runner;
  return OK;
}

void blood_onnx_counts(uint64_t handle, uint64_t *inputs, uint64_t *outputs) {
  Runner *runner = runner_at(handle);
  *inputs = runner->input_count;
  *outputs = runner->output_count;
}

static size_t element_width(ONNXTensorElementDataType type) {
  switch (type) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    return 1;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    return 2;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
    return 4;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    return 8;
  default:
    return 0;
  }
}

static int tensor_details(Runner *runner, int32_t kind, size_t index,
                          TensorDetails *details, int64_t *shape,
                          uint8_t *name_out, uint8_t *error, size_t capacity) {
  const OrtApi *api = runner->api;
  int is_input = kind == MODEL_INPUT;
  const char *name =
      is_input ? runner->input_names[index] : runner->output_names[index];

  OrtTypeInfo *port = NULL;
  OrtTensorTypeAndShapeInfo *result = NULL;
  const OrtTensorTypeAndShapeInfo *tensor = NULL;
  OrtStatus *status = NULL;
  if (kind == RUN_OUTPUT) {
    status = api->GetTensorTypeAndShape(runner->outputs[index], &result);
    tensor = result;
  } else {
    status = is_input
                 ? api->SessionGetInputTypeInfo(runner->session, index, &port)
                 : api->SessionGetOutputTypeInfo(runner->session, index, &port);
    if (status == NULL) {
      status = api->CastTypeInfoToTensorInfo(port, &tensor);
    }
  }
  size_t rank = 0;
  size_t bytes = 0;
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  int outcome = check(api, status, error, capacity);
  if (outcome != OK) {
    goto cleanup;
  }
  if (tensor == NULL) {
    outcome = report(error, capacity, "model values must be dense tensors");
    goto cleanup;
  }
  if (check(api, api->GetTensorElementType(tensor, &type), error, capacity) !=
          OK ||
      check(api, api->GetDimensionsCount(tensor, &rank), error, capacity) !=
          OK) {
    outcome = FAILED;
    goto cleanup;
  }
  if (element_width(type) == 0) {
    outcome = report(error, capacity, "unsupported tensor element type");
    goto cleanup;
  }
  if (kind == RUN_OUTPUT &&
      check(api, api->GetTensorSizeInBytes(runner->outputs[index], &bytes),
            error, capacity) != OK) {
    outcome = FAILED;
    goto cleanup;
  }
  if (shape != NULL && rank != 0 &&
      check(api, api->GetDimensions(tensor, shape, rank), error, capacity) !=
          OK) {
    outcome = FAILED;
    goto cleanup;
  }
  details->name_bytes = strlen(name);
  details->rank = rank;
  details->data_bytes = bytes;
  details->element_type = type;
  if (name_out != NULL) {
    memcpy(name_out, name, details->name_bytes);
  }

cleanup:
  if (port != NULL) {
    api->ReleaseTypeInfo(port);
  }
  if (result != NULL) {
    api->ReleaseTensorTypeAndShapeInfo(result);
  }
  return outcome;
}

int32_t blood_onnx_details(uint64_t handle, int32_t kind, uint64_t index,
                           TensorDetails *details, uint8_t *error,
                           size_t capacity) {
  return tensor_details(runner_at(handle), kind, index, details, NULL, NULL,
                        error, capacity);
}

int32_t blood_onnx_describe(uint64_t handle, int32_t kind, uint64_t index,
                            int64_t *shape, size_t rank, uint8_t *name,
                            size_t name_bytes, uint8_t *error,
                            size_t capacity) {
  Runner *runner = runner_at(handle);
  TensorDetails details;
  if (tensor_details(runner, kind, index, &details, NULL, NULL, error,
                     capacity) != OK) {
    return FAILED;
  }
  if (rank != details.rank || name_bytes != details.name_bytes) {
    return report(error, capacity, "incorrect tensor metadata buffer size");
  }
  return tensor_details(runner, kind, index, &details, shape, name, error,
                        capacity);
}

static int validate_tensor(ONNXTensorElementDataType type, const int64_t *shape,
                           size_t rank, const uint8_t *data, size_t bytes) {
  size_t width = element_width(type);
  if (width == 0) {
    return FAILED;
  }
  size_t elements = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] < 0 ||
        (shape[i] != 0 && elements > SIZE_MAX / (uint64_t)shape[i])) {
      return FAILED;
    }
    elements *= (size_t)shape[i];
  }
  if (elements > SIZE_MAX / width || elements * width != bytes) {
    return FAILED;
  }
  if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
    for (size_t i = 0; i < bytes; ++i) {
      if (data[i] > 1) {
        return FAILED;
      }
    }
  }
  return OK;
}

int32_t blood_onnx_feed(uint64_t handle, const uint8_t *name, size_t name_bytes,
                        int32_t element_type, const int64_t *shape, size_t rank,
                        const uint8_t *data, size_t bytes, uint8_t *error,
                        size_t capacity) {
  Runner *runner = runner_at(handle);
  size_t index = 0;
  for (; index < runner->input_count; ++index) {
    const char *expected = runner->input_names[index];
    if (strlen(expected) == name_bytes &&
        memcmp(expected, name, name_bytes) == 0) {
      break;
    }
  }
  if (index == runner->input_count) {
    return report(error, capacity, "unknown model input name");
  }
  if (runner->inputs[index] != NULL) {
    return report(error, capacity, "duplicate model input name");
  }
  const ONNXTensorElementDataType type = element_type;
  if (validate_tensor(type, shape, rank, data, bytes) != OK) {
    return report(error, capacity,
                  "invalid input tensor type, shape, or data size");
  }
  const OrtApi *api = runner->api;
  if (check(api,
            api->CreateTensorAsOrtValue(runner->allocator, shape, rank, type,
                                        &runner->inputs[index]),
            error, capacity) != OK) {
    return FAILED;
  }

  if (bytes != 0) {
    void *destination = NULL;
    if (check(api,
              api->GetTensorMutableData(runner->inputs[index], &destination),
              error, capacity) != OK) {
      return FAILED;
    }
    memcpy(destination, data, bytes);
  }
  return OK;
}

int32_t blood_onnx_execute(uint64_t handle, uint8_t *error, size_t capacity) {
  Runner *runner = runner_at(handle);
  for (size_t i = 0; i < runner->input_count; ++i) {
    if (runner->inputs[i] == NULL) {
      return report(error, capacity, "missing required model input");
    }
  }

  return check(runner->api,
               runner->api->Run(runner->session, NULL,
                                (const char *const *)runner->input_names,
                                (const OrtValue *const *)runner->inputs,
                                runner->input_count,
                                (const char *const *)runner->output_names,
                                runner->output_count, runner->outputs),
               error, capacity);
}

int32_t blood_onnx_copy_output(uint64_t handle, uint64_t index, uint8_t *data,
                               size_t bytes, uint8_t *error, size_t capacity) {
  Runner *runner = runner_at(handle);
  const OrtApi *api = runner->api;
  size_t actual = 0;
  if (check(api, api->GetTensorSizeInBytes(runner->outputs[index], &actual),
            error, capacity) != OK) {
    return FAILED;
  }
  if (bytes != actual) {
    return report(error, capacity, "incorrect output tensor buffer size");
  }
  if (bytes == 0) {
    return OK;
  }
  const OrtMemoryInfo *memory = NULL;
  if (check(api, api->GetTensorMemoryInfo(runner->outputs[index], &memory),
            error, capacity) != OK) {
    return FAILED;
  }
  OrtMemoryInfoDeviceType device;
  api->MemoryInfoGetDeviceType(memory, &device);
  if (device != OrtMemoryInfoDeviceType_CPU) {
    return report(error, capacity,
                  "output tensor is not in CPU-accessible memory");
  }

  void *source = NULL;
  if (check(api, api->GetTensorMutableData(runner->outputs[index], &source),
            error, capacity) != OK) {
    return FAILED;
  }
  memcpy(data, source, bytes);
  return OK;
}
