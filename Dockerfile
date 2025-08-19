FROM public.ecr.aws/lambda/python:3.11

RUN yum update -y && \
    yum groupinstall -y "Development Tools" && \
    yum install -y curl tar xz python3-devel && \
    curl -L https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz | \
    tar -xJ --strip-components=1 -C /usr/local/bin/ && \
    chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe && \
    yum clean all

WORKDIR ${LAMBDA_TASK_ROOT}

RUN pip install --upgrade pip setuptools wheel
RUN pip install numpy==1.24.3 --only-binary=:all:

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY transcribe.py .
COPY translate.py .
COPY generate_video.py .
COPY lambda_function.py .

CMD ["lambda_function.lambda_handler"]