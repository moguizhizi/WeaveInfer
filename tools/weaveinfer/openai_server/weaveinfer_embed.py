import asyncio
import logging
import json
import traceback
from fastapi import Request

from .protocal.openai_protocol import *

class WeaveInferEmbed:
  """将向量请求交给服务持有的模型，按请求决定是否归一化。"""
  def __init__(self,
               model_name,
               model):
    self.model_name = model_name  # 对外暴露的模型标识。
    self.model = model  # 借用服务的模型实例，生命周期由服务管理。

  def embedding_sentence(self, request: EmbedRequest, raw_request: Request):
      return self.model.embedding_sentence(request.inputs, request.normalize)
