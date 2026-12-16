import asyncio
import logging
import json
import traceback
from fastapi import Request

from .protocal.openai_protocol import *

class WeaveInferReranker:
  """使用服务持有的重排模型为查询与候选文本对打分。"""
  def __init__(self,
               model_name,
               model):
    self.model_name = model_name  # 对外暴露的模型标识。
    self.model = model  # 借用服务的模型实例，生命周期由服务管理。

  def rerank(self, request: RerankRequest, raw_request: Request):
      query = request.query
      pairs = []
      for text in request.texts:
         pairs.append([query, text])
      scores = self.model.reranker_compute_score(pairs = pairs)
      ret = []
      for i in range(len(request.texts)):
        now = {'index': i, 'score': scores[i]}
        if (request.return_text):
           now['text'] = request.texts[i]
        ret.append(now)
      ret = sorted(ret, key = lambda x : -x['score'])
      return ret
