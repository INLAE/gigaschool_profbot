import os
from dotenv import load_dotenv

load_dotenv()


class BotConfig:
    def __init__(self):
        self.bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:8000")
        self.max_message_length: int = 4000   # запас до лимита Telegram 4096
        self.message_delay: float = 0.5

    def validate(self) -> bool:
        if not self.bot_token:
            print("ОШИБКА: TELEGRAM_BOT_TOKEN не задан")
            return False
        return True


config = BotConfig()
