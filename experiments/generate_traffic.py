
import time
import requests

URLS = [
    "http://localhost:8001/order",
    "http://localhost:8002/pay",
    "http://localhost:8003/stock"
]

while True:
    for url in URLS:
        try:
            response = requests.get(url, timeout=10)
            print(url, response.status_code)
        except requests.RequestException as error:
            print(url, error)

    time.sleep(1)
