FROM cuda:latest
COPY requirements.txt /app/algorithm/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /app/algorithm/requirements.txt
COPY . /app/algorithm/
RUN chmod +x /app/algorithm/run.py
