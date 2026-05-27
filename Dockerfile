FROM python:3.10-slim 

WORKDIR /fast_app            

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r ./requirements.txt

COPY . .    

EXPOSE 8005

CMD ["python", "./main.py"]