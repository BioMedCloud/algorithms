# Use one of the base images.
FROM cuda:latest

# Copy only the requirements.txt first.
COPY requirements.txt /app/algorithm/requirements.txt

# Install the Python packages that are needed by this algorithm.
RUN pip install --no-cache-dir -r /app/algorithm/requirements.txt

# Copy the rest of the algorithm code.
COPY . /app/algorithm/

# Make `run.py` executable.
# This is needed when file permissions are not preserved during zipping.
RUN chmod +x /app/algorithm/run.py

# The child image inherits the base image's CMD, so there's nothing to add here.

