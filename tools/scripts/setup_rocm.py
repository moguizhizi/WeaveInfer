from setuptools import setup

server_require = ['fastapi', 'pydantic', 'openai', 'shortuuid', 'uvicorn']
webui_require = ['streamlit-chat']
download_require = ['aria2']
all_require = server_require + webui_require + download_require

setup (
    name = "weaveinfer-rocm",
    version = "0.1.7.1",
    author = "huangyuyang",
    author_email = "ztxz16@foxmail.com",
    description = "WeaveInfer inference engine",
    url = "https://github.com/moguizhizi/WeaveInfer",
    entry_points = {
        'console_scripts' : [
            'ftllm=ftllm.cli:main'
        ]
    },
    packages = ['ftllm', 'ftllm.openai_server', 'ftllm.openai_server.protocal',
                'ftllm.openai_server.tool_parsers', 'ftllm.pd'],
    package_data = {
        'ftllm': ['libweaveinfer_tools*.so', 'libweaveinfer_tools.dylib', 'weaveinfer_tools.dll',
                  'libnuma.so.*', 'build_info.json', 'weaveinfer_tp_worker', 'weaveinfer_tp_check',
                  'weaveinfer_tp_generate', 'weaveinfer_moe_generate'],
        'ftllm.pd': ['_pd_core*.so'],
    },
    install_requires=[
        'pyreadline3',
        'transformers',
        'jinja2>=3.1.0'
    ] + all_require,
    extras_require={
        'all': all_require,
        'server': server_require,
        'webui': webui_require
    },
)
