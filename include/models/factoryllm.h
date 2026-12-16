#pragma once
#include "chatglm.h"
#include "moss.h"
#include "basellm.h"
#include "llama.h"
#include "qwen.h"
#include "fastllm.h"

enum LLM_TYPE {
	LLM_TYPE_CHATGLM = 0,
	LLM_TYPE_MOSS = 1,
	LLM_TYPE_VICUNA = 2,
	LLM_TYPE_BAICHUAN = 3,
    LLM_TYPE_QWEN = 4
};

class factoryllm {
public:
    factoryllm() {};

    ~factoryllm() {};

    weaveinfer::basellm *createllm(LLM_TYPE type) {
        weaveinfer::basellm *pLLM = NULL;
        switch (type) {
            case LLM_TYPE_CHATGLM:
                pLLM = new weaveinfer::ChatGLMModel();
                break;
            case LLM_TYPE_MOSS:
                pLLM = new weaveinfer::MOSSModel();
                break;
            case LLM_TYPE_VICUNA:
                pLLM = new weaveinfer::LlamaModel();
                break;
            default:
                pLLM = new weaveinfer::QWenModel();
                break;
        }
        return pLLM;
    };
};