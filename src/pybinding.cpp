#include "model.h"
#include "factoryllm.h"

#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda.cuh"
#endif

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/chrono.h>
#include <pybind11/functional.h>
#include <unordered_map>

namespace py = pybind11;
using namespace pybind11::literals;  

namespace pyweaveinfer{
  // TODO GPU内存不释放的bug
  // 对接不断更新的后端接口
  // 需优化，减少内存拷贝
  
  weaveinfer::Data Embedding(const weaveinfer::Data &input, weaveinfer::Data &weight, weaveinfer::Data &output){
    weaveinfer::Embedding(input, weight, output);
    // output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }
  weaveinfer::Data &RMSNorm(const weaveinfer::Data &input, const weaveinfer::Data &weight, float eps, weaveinfer::Data &output){
    // weaveinfer::Data output;
    // std::cout<<"run rms norm"<<std::endl;
    weaveinfer::RMSNorm(input, weight, eps, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data LayerNorm(weaveinfer::Data &input, weaveinfer::Data &gamma, weaveinfer::Data &beta, int axis){
    weaveinfer::Data output;
    weaveinfer::LayerNorm(input, gamma, beta, axis, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Linear(weaveinfer::Data &input, weaveinfer::Data &weight, const weaveinfer::Data &bias, weaveinfer::Data &output){
    // weaveinfer::Data output;
    weaveinfer::Linear(input, weight, bias, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data MatMul(const weaveinfer::Data &input0, const weaveinfer::Data &input1, float alpha){
    weaveinfer::Data output;
    weaveinfer::MatMul(input0, input1, output, alpha);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Attention(const weaveinfer::Data &q, const weaveinfer::Data &k, const weaveinfer::Data &v, const weaveinfer::Data &mask,
                   int group, float scale, int attentionType, weaveinfer::Data &output) {
    weaveinfer::Attention(q, k, v, mask, output, group, scale, attentionType);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Softmax(const weaveinfer::Data &input,int axis) {
    weaveinfer::Data output;
    weaveinfer::Softmax(input, output, axis);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Silu(const weaveinfer::Data &input) {
    weaveinfer::Data output;
    weaveinfer::Silu(input, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Gelu(const weaveinfer::Data &input) {
    weaveinfer::Data output;
    weaveinfer::GeluNew(input, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Swiglu(const weaveinfer::Data &input, weaveinfer::Data &output) {
    weaveinfer::Swiglu(input, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Mul(const weaveinfer::Data &input, float v, weaveinfer::Data &output){
    weaveinfer::Mul(input, v, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Add(weaveinfer::Data &input0, const weaveinfer::Data &input1, float alpha) {
    // weaveinfer::Data output;
    weaveinfer::AddTo(input0, input1, alpha);
    input0.ToDevice(weaveinfer::DataDevice::CPU);
    return input0;
  }

  weaveinfer::Data Split(const weaveinfer::Data &input, int axis, int start, int end, weaveinfer::Data &output){
    weaveinfer::Split(input, axis, start, end, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Permute(const weaveinfer::Data &input, const std::vector<int> &axis, weaveinfer::Data &output){
    weaveinfer::Permute(input, axis, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data Cat(const weaveinfer::Data &input0, const weaveinfer::Data &input1, int axis) {
    weaveinfer::Data output;
    weaveinfer::Cat(input0, input1, axis, output);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data CatDirect(weaveinfer::Data &input0, const weaveinfer::Data &input1, int axis) {
    weaveinfer::CatDirect(input0, input1, axis);
    input0.ToDevice(weaveinfer::DataDevice::CPU);
    return input0;
  }

  weaveinfer::Data TopK(const weaveinfer::Data &input, int topk, weaveinfer::Data &output) {
    weaveinfer::TopK(input, output, topk);
    output.ToDevice(weaveinfer::DataDevice::CPU);
    return output;
  }

  weaveinfer::Data RotatePosition2D(weaveinfer::Data &input, const weaveinfer::Data &positionIds, weaveinfer::Data &sinData, weaveinfer::Data &cosData, int rotaryDim){
    weaveinfer::RotatePosition2D(input, positionIds, sinData, cosData, rotaryDim);
    // input.ToDevice(weaveinfer::DataDevice::CPU);
    return input;
  }

  weaveinfer::Data NearlyRotatePosition2D(weaveinfer::Data &input,
                          const weaveinfer::Data &positionIds,
                          weaveinfer::Data &sinData,
                          weaveinfer::Data &cosData,
                          int rotaryDim){
    weaveinfer::NearlyRotatePosition2D(input, positionIds, sinData, cosData, rotaryDim);
    input.ToDevice(weaveinfer::DataDevice::CPU);
    return input;
  }

  std::string String(const weaveinfer::Data &data){
    std::string ss;
    ss += "tensor([";
    int last_dim = data.dims.back();
    int n = data.Count(0) / last_dim, m = last_dim;
    for (int i = 0; i < n; i++) {
      if (i > 0) ss += "\n";
      for (int j = 0; j < 3 && j < m; j++) {
          if (j>0) ss += ", ";
          ss += std::to_string(reinterpret_cast<float*>(data.cpuData)[i*m+j]);
      }
      if (m > 3) {
          ss += "..., ";
          for (int j = 0; j < 3 && j < m; j++) {
            if (j>0) ss += ", ";
            ss += std::to_string(reinterpret_cast<float*>(data.cpuData)[i*m + (m-3+j)]);
          }
      }
      
    }
    ss += "])";
    return ss;
  }

  std::vector<int> GetDims(const weaveinfer::Data &data){
    return data.dims;
  }

  int GetSize(const weaveinfer::Data &data, int idx){
     int n = data.dims.size();
     idx = (idx + n) % n;
     return data.dims[idx];
  }
  

  weaveinfer::Data ToDevice(weaveinfer::Data &data, const std::string &devices){
    size_t pos = devices.find(":");
    int len = devices.length();

    std::vector<int>deviceIds;
    std::string deviceStr = devices; 
    int device = weaveinfer::DataDevice::CPU;
    int deviceNum = 0;

    if (pos != -1){
      int deviceNum = atoi(devices.substr(pos, len-pos-1).c_str());
      deviceStr = devices.substr(0, pos);
    }

    deviceIds = {deviceNum};
    std::cout<<deviceStr<<std::endl;

    if (deviceStr == "cuda"){
       data.ToDevice(weaveinfer::DataDevice::CUDA, deviceIds);
    }else{
       data.ToDevice(weaveinfer::DataDevice::CPU, deviceIds);
    }
    return data;
  }


  weaveinfer::Data ToCuda(weaveinfer::Data &data){
    std::vector<int>deviceIds{0};
    data.ToDevice(weaveinfer::DataDevice::CUDA, deviceIds);
    return data;
  }

  weaveinfer::Data ToCpu(weaveinfer::Data &data){
    std::vector<int>deviceIds{0};
    data.ToDevice(weaveinfer::DataDevice::CPU, deviceIds);
    return data;
  }


  // TODO:fix data double free bug
  template<typename data_t = float>
  py::array_t<data_t> ToNumpy(weaveinfer::Data &data){
      py::capsule free_when_done_d(data.cpuData, [](void* f) {
            delete[] f;
      });
      std::vector<uint64_t> newStrides(std::move(data.strides));
      for (auto &stride:newStrides){
        stride *= sizeof(data_t);
      }
      return py::array_t<data_t>(
                data.dims,  // shape
                newStrides,  // C-style contiguous strides for each index
                (data_t*)data.cpuData,  // the data pointer
                free_when_done_d
            );
  }


  class Tensor {
  public:

    Tensor(){}

    Tensor(const Tensor& rhs){
      this->ptr = rhs.ptr;
    }

    Tensor(weaveinfer::DataType type) {
      // auto *tensor = new weaveinfer::Data(type);
      ptr = std::make_shared<weaveinfer::Data>(type);
    }

    Tensor(weaveinfer::DataType type, const std::vector<int> &dims) {
      // auto *tensor = new weaveinfer::Data(type, dims);
      this->ptr = std::make_shared<weaveinfer::Data>(type, dims);
    }

    Tensor(weaveinfer::DataType type, const std::vector<int> &dims, const std::vector<float> &data){
        // auto *tensor = new weaveinfer::Data(type, dims, data);
        this->ptr = std::make_shared<weaveinfer::Data>(type, dims, data);
    }

    Tensor(weaveinfer::Data &data){
      // auto *tensor = new weaveinfer::Data(data);
      this->ptr = std::make_shared<weaveinfer::Data>(data);
    }

    py::buffer_info MemBuffer(){
      std::vector<uint64_t> newStrides(std::move(ptr->strides));
      for(auto &stride:newStrides){
        stride *= sizeof(float);
      }
      return py::buffer_info(
          ptr->cpuData,                               /* Pointer to buffer */
          sizeof(float),                          /* Size of one scalar */
          py::format_descriptor<float>::format(), /* Python struct-style format descriptor */
          ptr->dims.size(),                                      /* Number of dimensions */
          ptr->dims,                 /* Buffer dimensions */
          newStrides                  /* Strides (in bytes) for each index */
      );
    }

    py::list ToList(){
      auto n = this->Count(0);
      py::list data(n);
      for (int i = 0; i < n; i++) 
        data.append(((float*)ptr->cpuData)[i]);
      return data;
    }

    uint64_t Count(int idx) const {
      return this->ptr->Count(idx);
    }

    std::vector<int> GetDims() const {
      return this->ptr->dims;
    }

    int GetSize(int idx) const {
      int n = ptr->dims.size();
      idx = (idx + n) % n;
      return ptr->dims[idx];
    }

    std::vector<int> GetExpansionDims () const{
      return this->ptr->expansionDims;
    }

    void Reshape(const std::vector<int> &dims){
      ptr->Reshape(dims);
    }

    void Expansion(const std::vector<int> &dims) {
      ptr->Expansion(dims);
    }

    std::string HostString(){
      std::string ss;
      ss += "tensor([";
      int last_dim = this->ptr->dims.back();
      int n = this->ptr->Count(0) / last_dim, m = last_dim;
      for (int i = 0; i < n; i++) {
        if (i > 0) ss += "\n";
        for (int j = 0; j < 3 && j < m; j++) {
            if (j>0) ss += ", ";
            ss += std::to_string(reinterpret_cast<float*>(this->ptr->cpuData)[i*m+j]);
        }
        if (m > 3) {
            ss += "..., ";
            for (int j = 0; j < 3 && j < m; j++) {
              if (j>0) ss += ", ";
              ss += std::to_string(reinterpret_cast<float*>(this->ptr->cpuData)[i*m + (m-3+j)]);
            }
        }
      }
      ss += "])";
      return ss;
    }

    std::shared_ptr<weaveinfer::Data> ptr;
  };

  weaveinfer::WeightMap &LoadWeights(const std::string &fileName){
    weaveinfer::WeightMap wm;
    wm.LoadFromFile(fileName);
    return wm;
  }

  // 浅拷贝
  template<typename data_t>
  weaveinfer::Data fromNumpy(pybind11::array_t<data_t> NpData){
    pybind11::buffer_info buf = NpData.request();
    // printf("%u \n", buf.ptr);
    data_t *ptr = (data_t*) buf.ptr;

    std::vector<int> dataSize;
    uint64_t dataNum = 1;
    for (auto sz:buf.shape){
      dataSize.emplace_back((int)sz);
      dataNum *= sz;
    }

    std::vector<data_t>Vdata;
    for (int i=0;i<dataNum;i++){
      Vdata.emplace_back(*(ptr+i));
    }

    int n = buf.strides.size();
    std::vector<size_t> newStrides(n);
    std::vector<int> newShape(n);
    for (auto i=0;i<buf.strides.size();i++){
      newStrides[i] = buf.strides[i] / sizeof(data_t);
      newShape[i] = int(buf.shape[i]);
    }

    // output.dims = newShape;
    // output.dataType = weaveinfer::DataType::FLOAT32;
    // // output.Resize(newShape)
    // output.UpdateUnitSize();

    // output.strides = newStrides;
    // // std::memcpy(output.cpuData, ptr, output.GetBytes());
    // output.cpuData = (uint8_t*)ptr;

    // Tensor data = Tensor(weaveinfer::DataType::FLOAT32, dataSize, Vdata);
    weaveinfer::Data data = weaveinfer::Data(weaveinfer::DataType::FLOAT32, dataSize, Vdata);
    // output(std::move(weaveinfer::Data(weaveinfer::DataType::FLOAT32, dataSize, Vdata)));
    // = weaveinfer::Data(weaveinfer::DataType::FLOAT32, dataSize, Vdata);
    // printf("build end!!!\n");
    // std::memcpy(data.cpuData, ptr, data.GetBytes());
    return data;
  }
}

// #ifdef PY_API

namespace py = pybind11;
using namespace pybind11::literals;  

// template <typename... Args>
// using overload_cast_ = pybind11::detail::overload_cast_impl<Args...>;


using pastKV = std::vector<std::pair<weaveinfer::Data,weaveinfer::Data>>;
// PYBIND11_MAKE_OPAQUE(std::vector<std::pair<weaveinfer::Data,weaveinfer::Data>>);
PYBIND11_MAKE_OPAQUE(weaveinfer::Data);

PYBIND11_MODULE(pyweaveinfer, m) {
  m.doc() = "WeaveInfer Python bindings";
  
  py::class_<weaveinfer::GenerationConfig>(m, "GenerationConfig")
	  .def(py::init<>())
	  .def_readwrite("max_length", &weaveinfer::GenerationConfig::output_token_limit)
	  .def_readwrite("last_n", &weaveinfer::GenerationConfig::last_n)
	  .def_readwrite("repeat_penalty", &weaveinfer::GenerationConfig::repeat_penalty)
	  .def_readwrite("do_sample", &weaveinfer::GenerationConfig::do_sample)
	  .def_readwrite("top_k", &weaveinfer::GenerationConfig::top_k)
	  .def_readwrite("top_p", &weaveinfer::GenerationConfig::top_p)
	  .def_readwrite("temperature", &weaveinfer::GenerationConfig::temperature)
	  .def_readwrite("enable_hash_id", &weaveinfer::GenerationConfig::enable_hash_id)
	  .def("is_simple_greedy", &weaveinfer::GenerationConfig::IsSimpleGreedy);

  // high level
  m.def("set_threads", &weaveinfer::SetThreads)
    .def("get_threads", &weaveinfer::GetThreads)
    .def("set_low_memory", &weaveinfer::SetLowMemMode)
    .def("get_low_memory", &weaveinfer::GetLowMemMode)
    .def("set_kv_cache", &weaveinfer::SetKVCacheInCPU)
    .def("get_kv_cache", &weaveinfer::GetKVCacheInCPU)
    .def("set_device_map", &weaveinfer::SetDeviceMap)
    .def("create_llm", &weaveinfer::CreateLLMModelFromFile);
#ifdef USE_CUDA
  m.def("disable_cuda_malloc", &DisableCudaMalloc);
#endif
  m.def("std_hash", [](std::string input) -> size_t {
		return std::hash<std::string>{}(input);
  }); 

  // low level
  m.def("get_llm_type", &weaveinfer::GetModelTypeFromFile);
  m.def("llm_sampling", &weaveinfer::LLMSampling)
    .def("embedding", &pyweaveinfer::Embedding)
    .def("rms_norm", &pyweaveinfer::RMSNorm)
    .def("layer_norm", &pyweaveinfer::LayerNorm)
    .def("linear", &pyweaveinfer::Linear)
    .def("split", &pyweaveinfer::Split)
    .def("cat", &pyweaveinfer::Cat)
    .def("cat_direct", &pyweaveinfer::CatDirect)
    .def("matmul", &pyweaveinfer::MatMul)
    // .def("matmul_transB", &weaveinfer::MatMulTransB)
    .def("softmax", &pyweaveinfer::Softmax)
    .def("silu", &pyweaveinfer::Silu)
    .def("gelu", &pyweaveinfer::Gelu)
    .def("swiglu", &pyweaveinfer::Swiglu)
    .def("mul", &pyweaveinfer::Mul)
    .def("attention", &pyweaveinfer::Attention)
    .def("mul_to", &weaveinfer::MulTo)
    .def("add_to", &weaveinfer::AddTo)
    .def("add", &pyweaveinfer::Add)
    // .def("attention_mask", &weaveinfer::AttentionMask)
    // .def("alibi_mask", &weaveinfer::AlibiMask)
    .def("permute", &pyweaveinfer::Permute)
    .def("permute_", &weaveinfer::PermuteSelf)
    .def("topk", &pyweaveinfer::TopK)
    .def("rotateposition2D", &pyweaveinfer::RotatePosition2D)
    .def("nearlyrotateposition2D", &pyweaveinfer::NearlyRotatePosition2D)
    .def("llama_rotateposition2D", &weaveinfer::LlamaRotatePosition2D)
    // .def("repeat_penalty", &weaveinfer::RepeatPenalty);
    // .def("load", &pyweaveinfer::LoadWeights)
    .def("from_numpy", &pyweaveinfer::fromNumpy<float>);

  py::enum_<weaveinfer::DataType>(m, "DataType")
    .value("float32", weaveinfer::DataType::FLOAT32)
    .value("bfloat16", weaveinfer::DataType::BFLOAT16)
    .value("int16", weaveinfer::DataType::INT16)
    .value("int8", weaveinfer::DataType::INT8)
    .value("int4", weaveinfer::DataType::INT4)
    .value("int2", weaveinfer::DataType::INT2)
    .value("float16", weaveinfer::DataType::FLOAT16)
    .value("bit", weaveinfer::DataType::BIT)
    .value("int32param", weaveinfer::DataType::INT32PARAM)
    .export_values();

  py::class_<weaveinfer::Data>(m, "Tensor", py::buffer_protocol())
    .def_buffer([](weaveinfer::Data &m) -> py::buffer_info {
        std::vector<uint64_t> newStrides(std::move(m.strides));
        for(auto &stride:newStrides){
          stride *= sizeof(float);
        }
        return py::buffer_info(
            m.cpuData,                               /* Pointer to buffer */
            sizeof(float),                          /* Size of one scalar */
            py::format_descriptor<float>::format(), /* Python struct-style format descriptor */
            m.dims.size(),                                      /* Number of dimensions */
            m.dims,                 /* Buffer dimensions */
            newStrides
            // { sizeof(float) * m.dims[1],             /* Strides (in bytes) for each index */
            //   sizeof(float) }
        );
     })
    .def_readonly("shape", &weaveinfer::Data::dims)
    .def_readonly("expansionDims", &weaveinfer::Data::expansionDims)
    .def(py::init<>())
    .def(py::init<weaveinfer::DataType>())
    .def(py::init<weaveinfer::DataType, const std::vector<int>&>())
    .def(py::init<weaveinfer::DataType, const std::vector<int>&, const std::vector<float>&>())
    .def(py::init<weaveinfer::Data>())
    .def("copy_from", &weaveinfer::Data::CopyFrom)
    .def("count", &weaveinfer::Data::Count)
    .def("reshape", &weaveinfer::Data::Reshape)
    .def("expansion", &weaveinfer::Data::Expansion)
    .def("to_list", [](weaveinfer::Data& data){
      std::vector <float> vecData;
      for (int i = 0; i < data.Count(0); i++) {
            vecData.push_back(((float*)data.cpuData)[i]);
        }
        return vecData;
    })
    .def("__str__", &pyweaveinfer::String)
    .def("size", &pyweaveinfer::GetDims)
    .def("size", &pyweaveinfer::GetSize)
    .def("to", &pyweaveinfer::ToDevice)
    .def("cuda", &pyweaveinfer::ToCuda)
    .def("cpu", &pyweaveinfer::ToCpu);

  m.def("zeros", [](const std::vector<int> &dims, weaveinfer::DataType dtype)->weaveinfer::Data {
    int nums = 1;
    for (auto dim:dims){nums *= dim; } 
    std::vector<float>zero_data(nums, 0);
    auto data = weaveinfer::Data(dtype, dims, zero_data);
    return data;
  }, py::arg("dims"), py::arg("dtype"));


  py::class_<weaveinfer::Tokenizer>(m, "Tokenizer")
    .def_readonly("add_dummy_prefix", &weaveinfer::Tokenizer::addDummyPrefix)
    .def_readonly("remove_extra_whitespaces", &weaveinfer::Tokenizer::removeExtraWhitespaces)
    .def_readonly("byte_as_char", &weaveinfer::Tokenizer::byteAsChar)
    .def("encode", &weaveinfer::Tokenizer::Encode)
    // .def("decode", &weaveinfer::Tokenizer::Decode)
    .def("decode", &weaveinfer::Tokenizer::Decode, "Decode from Tensor")
    .def("decode", &weaveinfer::Tokenizer::DecodeTokens, "Decode from Vector")
    .def("decode_byte", [](weaveinfer::Tokenizer &tokenizer, const weaveinfer::Data &data){
      std::string ret = tokenizer.Decode(data);
      return py::bytes(ret);
    })
    .def("decode_byte", [](weaveinfer::Tokenizer &tokenizer, const std::vector<int>& data){
      std::string ret = tokenizer.DecodeTokens(data);
      return py::bytes(ret);
    })
    .def("clear", &weaveinfer::Tokenizer::Clear)
    .def("insert", &weaveinfer::Tokenizer::Insert)
    .def("set_special_tokens", &weaveinfer::Tokenizer::SetSpecialTokens);
  
  py::class_<weaveinfer::WeightMap>(m, "WeightMap")
    .def(py::init<>())
    .def_readonly("tokenizer", &weaveinfer::WeightMap::tokenizer)
    .def("load", &weaveinfer::WeightMap::LoadFromFile)
    .def("save_lowbit", &weaveinfer::WeightMap::SaveLowBitModel)
    .def("set_kv", &weaveinfer::WeightMap::AddDict)
    .def("set_weight", &weaveinfer::WeightMap::AddWeight)
    .def("__getitem__", [](weaveinfer::WeightMap &weight, std::string key){
        weaveinfer::Data &data = weight[key];
        return data; 
    }, py::return_value_policy::take_ownership)
    .def("keys", [](weaveinfer::WeightMap &weight){
      std::vector<std::string> keys;
      for (auto iter:weight.weight){
        keys.push_back(iter.first);
      }
      return keys;
    });
    
  py::class_<pyweaveinfer::Tensor>(m, "Tensor_", py::buffer_protocol())
    .def(py::init<>())
    .def(py::init<weaveinfer::DataType>())
    .def(py::init<weaveinfer::DataType, const std::vector<int>&>())
    .def(py::init<weaveinfer::DataType, const std::vector<int>&, const std::vector<float>&>())
    // .def(py::init<weaveinfer::Data>())
    .def_buffer(&pyweaveinfer::Tensor::MemBuffer)
    // .def("size", py::overload_cast<>(&pyweaveinfer::Tensor::GetDims))
    .def("size", &pyweaveinfer::Tensor::GetSize)
    .def("size", &pyweaveinfer::Tensor::GetDims)
    .def("expand_size", &pyweaveinfer::Tensor::GetExpansionDims)
    .def("count", &pyweaveinfer::Tensor::Count)
    .def("reshape", &pyweaveinfer::Tensor::Reshape)
    .def("expansion", &pyweaveinfer::Tensor::Expansion)
    .def("to_list", &pyweaveinfer::Tensor::ToList)
    .def("__str__", &pyweaveinfer::Tensor::HostString);
    // .def("numpy", &pyweaveinfer::ToNumpy<float>)
    // .def("to", &pyweaveinfer::ToDevice);

  // model classes
  py::class_<weaveinfer::basellm>(m, "basellm");

  py::class_<weaveinfer::ChatGLMModel, weaveinfer::basellm>(m, "ChatGLMModel")
    .def(py::init<>())
    .def_readonly("model_type", &weaveinfer::ChatGLMModel::model_type)
    .def_readonly("weight", &weaveinfer::ChatGLMModel::weight)
    .def_readonly("block_cnt", &weaveinfer::ChatGLMModel::block_cnt)
    .def_readonly("bos_token_id", &weaveinfer::ChatGLMModel::bos_token_id)
    .def_readonly("eos_token_id", &weaveinfer::ChatGLMModel::eos_token_id)
    .def_readonly("gmask_token_id", &weaveinfer::ChatGLMModel::gmask_token_id)
    .def("load_weights", &weaveinfer::ChatGLMModel::LoadFromFile)
    .def("make_input", &weaveinfer::ChatGLMModel::MakeInput)
    .def("make_history", &weaveinfer::ChatGLMModel::MakeHistory)
    .def("response", &weaveinfer::ChatGLMModel::Response)
    .def("batch_response", [](weaveinfer::ChatGLMModel &model,
                              const std::vector <std::string> &inputs,
                               RuntimeResultBatch retCb,
							   weaveinfer::GenerationConfig config)->std::vector<std::string> {
      std::vector <std::string> outputs;
      model.ResponseBatch(inputs, outputs, retCb, config);
      return outputs;
    })
    .def("warmup", &weaveinfer::ChatGLMModel::WarmUp)
    .def("forward",
        [](weaveinfer::ChatGLMModel &model,
           const weaveinfer::Data &inputIds,
           const weaveinfer::Data &attentionMask,
           const weaveinfer::Data &positionIds, std::vector<std::pair<weaveinfer::Data, weaveinfer::Data>> &pastKeyValues,
           const weaveinfer::GenerationConfig &generationConfig, const weaveinfer::LastTokensManager &tokens) {

          int retV = model.Forward(inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, tokens);
          return std::make_tuple(retV, pastKeyValues);
    })
    .def("launch_response", &weaveinfer::ChatGLMModel::LaunchResponseTokens)
    .def("fetch_response", &weaveinfer::ChatGLMModel::FetchResponseTokens)
    .def("save_lowbit_model", &weaveinfer::ChatGLMModel::SaveLowBitModel)
    .def("make_input", &weaveinfer::ChatGLMModel::MakeInput);

  py::class_<weaveinfer::MOSSModel, weaveinfer::basellm>(m, "MOSSModel")
    .def(py::init<>())
    .def_readonly("model_type", &weaveinfer::MOSSModel::model_type)
    .def_readonly("weight", &weaveinfer::MOSSModel::weight)
    .def_readonly("block_cnt", &weaveinfer::MOSSModel::block_cnt)
    .def_readonly("bos_token_id", &weaveinfer::MOSSModel::bos_token_id)
    .def_readonly("eos_token_id", &weaveinfer::MOSSModel::eos_token_id)
    .def("load_weights", &weaveinfer::MOSSModel::LoadFromFile)
    .def("make_input", &weaveinfer::MOSSModel::MakeInput)
    .def("make_history", &weaveinfer::MOSSModel::MakeHistory)
    .def("response", &weaveinfer::MOSSModel::Response)
    .def("batch_response", [](weaveinfer::MOSSModel &model,
                              const std::vector <std::string> &inputs,
                               RuntimeResultBatch retCb,
							   weaveinfer::GenerationConfig config)->std::vector<std::string> {
      std::vector <std::string> outputs;
      model.ResponseBatch(inputs, outputs, retCb, config);
      return outputs;
    })
    .def("forward",
        [](weaveinfer::MOSSModel &model,
           const weaveinfer::Data &inputIds,
           const weaveinfer::Data &attentionMask,
           const weaveinfer::Data &positionIds, std::vector<std::pair<weaveinfer::Data, weaveinfer::Data>> &pastKeyValues,
           const weaveinfer::GenerationConfig &generationConfig, const weaveinfer::LastTokensManager &tokens) {
          int retV = model.Forward(inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, tokens);
          return std::make_tuple(retV, pastKeyValues);
    })
    .def("launch_response", &weaveinfer::MOSSModel::LaunchResponseTokens)
    .def("fetch_response", &weaveinfer::MOSSModel::FetchResponseTokens)
    .def("save_lowbit_model", &weaveinfer::MOSSModel::SaveLowBitModel)
    .def("make_input", &weaveinfer::MOSSModel::MakeInput);

  py::class_<weaveinfer::LlamaModel, weaveinfer::basellm>(m, "LlamaModel")
    .def(py::init<>())
    .def_readonly("model_type", &weaveinfer::LlamaModel::model_type)
    .def_readonly("weight", &weaveinfer::LlamaModel::weight)
    .def_readonly("block_cnt", &weaveinfer::LlamaModel::block_cnt)
    .def_readonly("bos_token_id", &weaveinfer::LlamaModel::bos_token_id)
    .def_readonly("eos_token_id", &weaveinfer::LlamaModel::eos_token_id)
    .def("load_weights", &weaveinfer::LlamaModel::LoadFromFile)
    .def("make_input", &weaveinfer::LlamaModel::MakeInput)
    .def("make_history", &weaveinfer::LlamaModel::MakeHistory)
    .def("response", &weaveinfer::LlamaModel::Response)
    .def("batch_response", [](weaveinfer::LlamaModel &model,
                              const std::vector <std::string> &inputs,
                               RuntimeResultBatch retCb,
							   weaveinfer::GenerationConfig config)->std::vector<std::string> {
      std::vector <std::string> outputs;
      model.ResponseBatch(inputs, outputs, retCb, config);
      return outputs;
    })
    .def("warmup", &weaveinfer::LlamaModel::WarmUp)
    .def("forward",
        [](weaveinfer::LlamaModel &model,
           const weaveinfer::Data &inputIds,
           const weaveinfer::Data &attentionMask,
           const weaveinfer::Data &positionIds, std::vector<std::pair<weaveinfer::Data, weaveinfer::Data>> &pastKeyValues,
           const weaveinfer::GenerationConfig &generationConfig, const weaveinfer::LastTokensManager &tokens) {
          int retV = model.Forward(inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, tokens);
          return std::make_tuple(retV, pastKeyValues);
    })
    .def("launch_response", &weaveinfer::LlamaModel::LaunchResponseTokens)
    .def("fetch_response", &weaveinfer::LlamaModel::FetchResponseTokens)
    .def("save_lowbit_model", &weaveinfer::LlamaModel::SaveLowBitModel)
    .def("make_input", &weaveinfer::LlamaModel::MakeInput);

  py::class_<weaveinfer::QWenModel, weaveinfer::basellm>(m, "QWenModel")
    .def(py::init<>())
    .def_readonly("model_type", &weaveinfer::QWenModel::model_type)
    .def_readonly("weight", &weaveinfer::QWenModel::weight)
    .def_readonly("block_cnt", &weaveinfer::QWenModel::block_cnt)
    .def_readonly("bos_token_id", &weaveinfer::QWenModel::bos_token_id)
    .def_readonly("eos_token_id", &weaveinfer::QWenModel::eos_token_id)
    .def("load_weights", &weaveinfer::QWenModel::LoadFromFile)
    .def("make_input", &weaveinfer::QWenModel::MakeInput)
    .def("make_history", &weaveinfer::QWenModel::MakeHistory)
    .def("response", &weaveinfer::QWenModel::Response)
    .def("batch_response", [](weaveinfer::QWenModel &model,
                                const std::vector <std::string> &inputs,
                                RuntimeResultBatch retCb,
                                weaveinfer::GenerationConfig config)->std::vector<std::string> {
        std::vector <std::string> outputs;
        model.ResponseBatch(inputs, outputs, retCb, config);
        return outputs;
    })
    .def("warmup", &weaveinfer::QWenModel::WarmUp)
    .def("forward",
        [](weaveinfer::QWenModel &model,
            const weaveinfer::Data &inputIds,
            const weaveinfer::Data &attentionMask,
            const weaveinfer::Data &positionIds, std::vector<std::pair<weaveinfer::Data, weaveinfer::Data>> &pastKeyValues,
            const weaveinfer::GenerationConfig &generationConfig, const weaveinfer::LastTokensManager &tokens) {

            int retV = model.Forward(inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, tokens);
            return std::make_tuple(retV, pastKeyValues);
    })
    .def("launch_response", &weaveinfer::QWenModel::LaunchResponseTokens)
    .def("fetch_response", &weaveinfer::QWenModel::FetchResponseTokens)
    .def("save_lowbit_model", &weaveinfer::QWenModel::SaveLowBitModel)
    .def("make_input", &weaveinfer::QWenModel::MakeInput);

#ifdef VERSION_INFO
    m.attr("__version__") = VERSION_INFO;
#else
    m.attr("__version__") = "dev";
#endif

}

// #endif
