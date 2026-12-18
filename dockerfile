# base image
FROM python:3.12-slim


# set working direactry
WORKDIR /app

# copy reqquiment file 
COPY requirements.txt .

# install requrements
RUN pip install --no-cache-dir -r requirements.txt


# copy rest of the code 
COPY . .

# Documents the port 
EXPOSE 8000

CMD streamlit run model_app.py --server.address=0.0.0.0 --server.port=$PORT