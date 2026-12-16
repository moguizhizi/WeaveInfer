#include "model.h"
#ifdef _WIN32
#include <stdlib.h>
#endif

std::map <std::string, weaveinfer::DataType> dataTypeDict = {
    {"float32", weaveinfer::DataType::FLOAT32},
    {"half", weaveinfer::DataType::FLOAT16},
    {"float16", weaveinfer::DataType::FLOAT16},
    {"int8", weaveinfer::DataType::INT8},
    {"int4", weaveinfer::DataType::INT4_NOZERO},
    {"int4z", weaveinfer::DataType::INT4},
    {"int4g", weaveinfer::DataType::INT4_GROUP},
    {"bfloat16", weaveinfer::DataType::BFLOAT16},
    {"bf16", weaveinfer::DataType::BFLOAT16},
    {"fp8", weaveinfer::DataType::FP8_E4M3},
    {"float8", weaveinfer::DataType::FP8_E4M3},
    {"fp8_e4m3", weaveinfer::DataType::FP8_E4M3}
};

struct RunConfig {
    std::string path = "chatglm-6b-int4.bin"; // 模型文件路径
    std::string systemPrompt = "";
    std::set <std::string> eosToken;
    int threads = 4; // 使用的线程数
    bool lowMemMode = false; // 是否使用低内存模式

    weaveinfer::DataType dtype = weaveinfer::DataType::FLOAT16;
    weaveinfer::DataType moeDtype = weaveinfer::DataType::FLOAT32;
    weaveinfer::DataType atype = weaveinfer::DataType::FLOAT32;
    int groupCnt = -1;
    int moeGroupCnt = -1;
    bool useMoeDtype = false;
};

void Usage() {
    std::cout << "Usage:" << std::endl;
    std::cout << "[-h|--help]:                  显示帮助" << std::endl;
    std::cout << "<-p|--path> <args>:           模型文件的路径" << std::endl;
    std::cout << "<-t|--threads> <args>:        使用的线程数量" << std::endl;
    std::cout << "<-l|--low>:                   使用低内存模式" << std::endl;
    std::cout << "<--system> <args>:            设置系统提示词(system prompt)" << std::endl;
    std::cout << "<--eos_token> <args>:         设置eos token" << std::endl;
    std::cout << "<--dtype> <args>:             设置权重类型(读取hf文件时生效)" << std::endl;
    std::cout << "<--moe_dtype> <args>:         设置MoE expert权重类型(读取hf文件时生效)" << std::endl;
    std::cout << "<--atype> <args>:             设置推理使用的数据类型(float32/float16)" << std::endl;
    std::cout << "<--top_p> <args>:             采样参数top_p" << std::endl;
    std::cout << "<--top_k> <args>:             采样参数top_k" << std::endl;
    std::cout << "<--temperature> <args>:       采样参数温度，越高结果越不固定" << std::endl;
    std::cout << "<--repeat_penalty> <args>:    采样参数重复惩罚" << std::endl;
}

void ParseArgs(int argc, char **argv, RunConfig &config, weaveinfer::GenerationConfig &generationConfig) {
    std::vector <std::string> sargv;
    for (int i = 0; i < argc; i++) {
        sargv.push_back(std::string(argv[i]));
    }
    for (int i = 1; i < argc; i++) {
        if (sargv[i] == "-h" || sargv[i] == "--help") {
            Usage();
            exit(0);
        } else if (sargv[i] == "-p" || sargv[i] == "--path") {
            config.path = sargv[++i];
        } else if (sargv[i] == "-t" || sargv[i] == "--threads") {
            config.threads = atoi(sargv[++i].c_str());
        } else if (sargv[i] == "-l" || sargv[i] == "--low") {
            config.lowMemMode = true;
        } else if (sargv[i] == "-m" || sargv[i] == "--model") {
            i++;
        } else if (sargv[i] == "--top_p") {
            generationConfig.top_p = atof(sargv[++i].c_str());
        } else if (sargv[i] == "--top_k") {
            generationConfig.top_k = atof(sargv[++i].c_str());
        } else if (sargv[i] == "--temperature") {
            generationConfig.temperature = atof(sargv[++i].c_str());
        } else if (sargv[i] == "--repeat_penalty") {
            generationConfig.repeat_penalty = atof(sargv[++i].c_str());
        } else if (sargv[i] == "--system") {
            config.systemPrompt = sargv[++i];
        } else if (sargv[i] == "--eos_token") {
            config.eosToken.insert(sargv[++i]);
        } else if (sargv[i] == "--dtype") {
            std::string dtypeStr = sargv[++i];
            if (dtypeStr.size() > 5 && dtypeStr.substr(0, 5) == "int4g") {
                config.groupCnt = atoi(dtypeStr.substr(5).c_str());
                dtypeStr = dtypeStr.substr(0, 5);
            }
            weaveinfer::AssertInFastLLM(dataTypeDict.find(dtypeStr) != dataTypeDict.end(),
                                    "Unsupport data type: " + dtypeStr);
            config.dtype = dataTypeDict[dtypeStr];
        } else if (sargv[i] == "--moe_dtype") {
            std::string dtypeStr = sargv[++i];
            if (dtypeStr.size() > 5 && dtypeStr.substr(0, 5) == "int4g") {
                config.moeGroupCnt = atoi(dtypeStr.substr(5).c_str());
                dtypeStr = dtypeStr.substr(0, 5);
            }
            weaveinfer::AssertInFastLLM(dataTypeDict.find(dtypeStr) != dataTypeDict.end(),
                                    "Unsupport moe data type: " + dtypeStr);
            config.moeDtype = dataTypeDict[dtypeStr];
            config.useMoeDtype = true;
        } else if (sargv[i] == "--atype") {
            std::string atypeStr = sargv[++i];
            weaveinfer::AssertInFastLLM(dataTypeDict.find(atypeStr) != dataTypeDict.end(),
                                    "Unsupport act type: " + atypeStr);
            config.atype = dataTypeDict[atypeStr];
        } else {
            Usage();
            exit(-1);
        }
    }
}

int main(int argc, char **argv) {
#ifdef _WIN32
    system("chcp 65001");
#endif
    RunConfig config;
    weaveinfer::GenerationConfig generationConfig;
    ParseArgs(argc, argv, config, generationConfig);

    weaveinfer::PrintInstructionInfo();
    weaveinfer::SetThreads(config.threads);
    weaveinfer::SetLowMemMode(config.lowMemMode);
    if (!weaveinfer::FileExists(config.path)) {
        printf(u8"模型文件 %s 不存在！\n", config.path.c_str());
        exit(0);
    }
    bool isHFDir = weaveinfer::FileExists(config.path + "/config.json") || weaveinfer::FileExists(config.path + "config.json");
    auto model = !isHFDir ? weaveinfer::CreateLLMModelFromFile(config.path) :
                 weaveinfer::CreateLLMModelFromHF(config.path, config.dtype, config.groupCnt,
                                               false, "", "", false,
                                               config.useMoeDtype, config.moeDtype, config.moeGroupCnt);
    if (config.atype != weaveinfer::DataType::FLOAT32) {
        model->SetDataType(config.atype);
    }
    model->SetSaveHistoryChat(true);
    
    for (auto &it : config.eosToken) {
        generationConfig.stop_token_ids.insert(model->weight.tokenizer.GetTokenId(it));
    }
    std::string systemConfig = config.systemPrompt;
    weaveinfer::ChatMessages messages = config.systemPrompt.empty() ? weaveinfer::ChatMessages() : weaveinfer::ChatMessages({{"system", systemConfig}});

    static std::string modelType = model->model_type;
    printf(u8"欢迎使用 %s 模型. 输入内容对话，reset清空历史记录，stop退出程序.\n", model->model_type.c_str());

    while (true) {
        printf(u8"用户: ");
        std::string input;
        std::getline(std::cin, input);
        if (input == "reset") {
            messages = config.systemPrompt.empty() ? weaveinfer::ChatMessages() : weaveinfer::ChatMessages({{"system", config.systemPrompt}});
            continue;
        }
        if (input == "stop") {
            break;
        }
        messages.push_back(std::make_pair("user", input));
        std::string ret = model->Response(model->ApplyChatTemplate(messages), [](int index, const char* content) {
            if (index == 0) {
                printf("%s:%s", modelType.c_str(), content);
                fflush(stdout);
            }
            if (index > 0) {
                printf("%s", content);
                fflush(stdout);
            }
            if (index == -1) {
                printf("\n");
            }
        }, generationConfig);
        messages.push_back(std::make_pair("assistant", ret));
    }

    return 0;
}
