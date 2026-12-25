# Use one of the base images.
FROM cuda:latest

# Copy only the requirements.txt first.
COPY requirements.txt /app/algorithm/requirements.txt

# Install the Python packages that are needed by this algorithm.
RUN pip install --no-cache-dir -r /app/algorithm/requirements.txt

# Bake the ImageNet-pretrained ResNet-50 weights into the image,
# so training works even when the container has no internet access.
ENV TORCH_HOME=/app/algorithm/torch_cache
RUN python3 -c "from torchvision.models import resnet50, ResNet50_Weights; resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)"

# Copy the rest of the algorithm code.
COPY . /app/algorithm/

# Make `run.py` executable.
# This is needed when file permissions are not preserved during zipping.
RUN chmod +x /app/algorithm/run.py

# On the platform, images are graded with the trained model in `model/`, unless the config says otherwise.
ENV RESNET50_DEFAULT_MODE=predict

# The child image inherits the base image's CMD, so there's nothing to add here.
