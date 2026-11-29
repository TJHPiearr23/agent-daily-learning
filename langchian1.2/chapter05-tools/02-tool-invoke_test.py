from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()
import os

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL")

model = init_chat_model(
    model="deepseek-flash",
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL
)

# 声明一个函数
def get_weather(city: str) -> str:
    """
    Get the current weather for a given city.
    """
    return f"{city}的天气是晴朗的"

# 将函数绑定在函数上
model_with_tools = model.bind_tools([get_weather])

# 调用模型
response = model_with_tools.invoke("请告诉我北京的天气情况。")
from rich import print as rprint
rprint(response)
