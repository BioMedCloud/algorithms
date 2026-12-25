# Use one of the base images.
FROM cuda:latest

# Copy only the requirements.txt first.
COPY requirements.txt /app/algorithm/requirements.txt

# Install the Python packages that are needed by this algorithm.
# The pip of Ubuntu 22.04 can't build nnunetv2, so it is updated first.
RUN python3 -m pip install --no-cache-dir pip==25.3 \
    && python3 -m pip install --no-cache-dir -r /app/algorithm/requirements.txt

# Store the open TotalSegmentator weights in the image, so that a job never downloads anything.
# The build fails if their checksums differ from `weights.sha256`.
ENV TOTALSEG_HOME_DIR=/app/algorithm/weights
COPY segment.py weights.sha256 /app/algorithm/
COPY tools/download_weights.py /app/algorithm/tools/
RUN python3 /app/algorithm/tools/download_weights.py

# Copy the rest of the algorithm code.
COPY . /app/algorithm/

# Make `run.py` executable.
# This is needed when file permissions are not preserved during zipping.
RUN chmod +x /app/algorithm/run.py

# The child image inherits the base image's CMD, so there's nothing to add here.
