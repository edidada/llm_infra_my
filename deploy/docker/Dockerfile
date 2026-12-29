# 教学用 CPU 演示镜像：把 Python 版迷你推理引擎打包进容器。
# 基础镜像版本由 freshpin resolve docker:python 解析（python:3.15）。
# 镜像内不包含任何 GPU 依赖；GPU 实验代码（gpu/）不在镜像内。
FROM python:3.15

WORKDIR /app

# 只拷贝 Python 主目录（含 src/ 与 tests/），项目根目录不需要进镜像
COPY python/ /app/

ENV PYTHONPATH=/app/src

# 默认执行 `python -m llm_infra demo`；`docker run --rm 镜像 simulate` 可切换子命令
ENTRYPOINT ["python", "-m", "llm_infra"]
CMD ["demo"]