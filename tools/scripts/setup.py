import email
import os
from setuptools import setup

server_require = ['fastapi', 'pydantic', 'openai', 'shortuuid', 'uvicorn']
webui_require = ['streamlit-chat']
download_require = ['aria2']
tokenizer_require = ['tiktoken', 'blobfile', 'partial_json_parser']
video_require = ['imageio', 'imageio-ffmpeg']
all_require = server_require + webui_require + download_require + tokenizer_require + video_require

PACKAGE_INFO = {
    "release": {"name": "weaveinfer", "version": "0.1.7.1"},
    "nightly": {"name": "weaveinfer-nightly", "version": "0.0.0.3"},
}


def load_package_info_from_metadata():
    metadata_paths = [
        "PKG-INFO",
        "weaveinfer.egg-info/PKG-INFO",
        "weaveinfer_nightly.egg-info/PKG-INFO",
    ]
    for metadata_path in metadata_paths:
        if not os.path.exists(metadata_path):
            continue
        with open(metadata_path, "r", encoding = "utf-8") as metadata_file:
            metadata = email.message_from_file(metadata_file)
        name = metadata.get("Name")
        version = metadata.get("Version")
        if version and name in {info["name"] for info in PACKAGE_INFO.values()}:
            return {
                "name": name,
                "version": version,
            }
    return None


def resolve_package_info():
    if os.environ.get("WEAVEINFER_NIGHTLY", "0") == "1":
        return PACKAGE_INFO["nightly"]
    metadata_package_info = load_package_info_from_metadata()
    if metadata_package_info is not None:
        return metadata_package_info
    return PACKAGE_INFO["release"]


package_info = resolve_package_info()
package_name = package_info["name"]
package_version = package_info["version"]

setup (
    name = package_name,
    version = package_version,
    author = "huangyuyang",
    author_email = "ztxz16@foxmail.com",
    description = "WeaveInfer inference engine",
    url = "https://github.com/moguizhizi/WeaveInfer",
    entry_points = {
        'console_scripts' : [
            'weaveinfer=weaveinfer.cli:main'
        ]
    },
    packages = ['weaveinfer', 'weaveinfer.openai_server', 'weaveinfer.openai_server.protocal',
                'weaveinfer.openai_server.tool_parsers', 'weaveinfer.pd'],
    package_data = {
        'weaveinfer': ['libweaveinfer_tools*.so', 'libweaveinfer_tools.dylib', 'weaveinfer_tools.dll',
                  'libnuma.so.*', 'build_info.json', 'weaveinfer_tp_worker', 'weaveinfer_tp_check',
                  'weaveinfer_tp_generate', 'weaveinfer_moe_generate'],
        'weaveinfer.pd': ['_pd_core*.so'],
    },
    install_requires=[
        'pyreadline3',
        'transformers',
        'jinja2>=3.1.0',
        'nvidia-cuda-runtime-cu12',
        'nvidia-cublas-cu12',
        'nvidia-nccl-cu12'
    ] + all_require,
    extras_require={
        'all': all_require,
        'server': server_require,
        'webui': webui_require,
        'video': video_require,
    },
)
