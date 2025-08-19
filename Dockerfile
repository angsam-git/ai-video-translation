FROM public.ecr.aws/lambda/python:3.11

# Install build dependencies and ffmpeg
RUN yum update -y && \
    yum groupinstall -y "Development Tools" && \
    yum install -y curl tar xz python3-devel && \
    curl -L https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz | \
    tar -xJ --strip-components=1 -C /usr/local/bin/ && \
    chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe && \
    yum clean all

# Set working directory
WORKDIR ${LAMBDA_TASK_ROOT}

# Upgrade pip and install packages with pre-compiled wheels

# Upgrade pip and install numpy wheel first to avoid GCC build issues
RUN pip install --upgrade pip setuptools wheel
RUN pip install numpy==1.24.3 --only-binary=:all:

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your application code
COPY transcribe.py .
COPY translate.py .
COPY generate_audio.py .
COPY lambda_function.py .

# Set the CMD to your handler
CMD ["lambda_function.lambda_handler"]