"""
Абстракция для работы с различными LLM провайдерами через единый интерфейс.
Поддерживает Yandex Cloud и Langchain провайдеры.
"""
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple  # noqa: F401 – Tuple используется в аннотациях
import requests
from dotenv import load_dotenv

load_dotenv()


class LLMAdapter(ABC):
    """Абстрактный класс для работы с LLM"""
    
    @abstractmethod
    async def chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Выполняет чат-запрос к LLM
        
        Args:
            messages: Список сообщений в формате [{"role": "system|user|assistant", "text": "..."}]
            
        Returns:
            Текст ответа от LLM
        """
        pass
    
    @abstractmethod
    def chat_sync(self, messages: List[Dict[str, str]]) -> str:
        """
        Синхронная версия chat для случаев, когда async не нужен
        
        Args:
            messages: Список сообщений в формате [{"role": "system|user|assistant", "text": "..."}]
            
        Returns:
            Текст ответа от LLM
        """
        pass
    
    @abstractmethod
    def tool_call(self, message: str, tools: List[Dict], temperature: float = 0.6, max_tokens: int = 2000) -> Optional[Dict]:
        """
        Выполняет запрос с использованием tools (function calling)
        
        Args:
            message: Текст сообщения пользователя
            tools: Список инструментов в формате Yandex Cloud tools
            temperature: Температура генерации
            max_tokens: Максимальное количество токенов
            
        Returns:
            Словарь с аргументами вызванной функции или None
        """
        pass


class YandexAdapter(LLMAdapter):
    """Адаптер для работы с Yandex Cloud ML SDK"""
    
    def __init__(self, folder_id: Optional[str] = None, api_key: Optional[str] = None):
        from yandex_cloud_ml_sdk import YCloudML
        
        self.folder_id = folder_id or os.getenv('YANDEX_CLOUD_FOLDER', '')
        self.api_key = api_key or os.getenv('YANDEX_CLOUD_API_KEY', '')
        
        if not self.folder_id or not self.api_key:
            raise ValueError("YANDEX_CLOUD_FOLDER и YANDEX_CLOUD_API_KEY должны быть установлены в переменных окружения")
        
        sdk = YCloudML(folder_id=self.folder_id, auth=self.api_key)
        model_uri = f"gpt://{self.folder_id}/yandexgpt"
        self.model = sdk.models.completions(model_uri)
        self.model = self.model.configure(temperature=0.5)
    
    async def chat(self, messages: List[Dict[str, str]]) -> str:
        """Асинхронная версия chat (для Yandex SDK синхронная)"""
        return self.chat_sync(messages)
    
    def chat_sync(self, messages: List[Dict[str, str]]) -> (str, int):
        """Синхронный чат через Yandex SDK"""
        # Yandex SDK ожидает список словарей с "role" и "text"
        response = self.model.run(messages)
        return response.alternatives[0].text, response.usage.completion_tokens
    
    def tool_call(self, message: str, tools: List[Dict], temperature: float = 0.6, max_tokens: int = 2000) -> Optional[Tuple]:
        """Выполняет tool call через Yandex API"""
        url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "x-folder-id": self.folder_id
        }
        payload = {
            "modelUri": f"gpt://{self.folder_id}/yandexgpt",
            "completionOptions": {
                "temperature": temperature,
                "maxTokens": max_tokens
            },
            "tools": tools,
            "messages": [
                {
                    "role": "user",
                    "text": message
                }
            ]
        }
        response = requests.post(url, headers=headers, json=payload)
        result = response.json()['result']['alternatives'][0]['message']
        llm_tokens = response.json()['result']['usage']['completionTokens']
        if result.get('toolCallList'):
            return result['toolCallList']['toolCalls'][0]['functionCall']['arguments'], int(llm_tokens)
        return None, 0


class LangchainAdapter(LLMAdapter):
    """Адаптер для работы с Langchain провайдерами"""
    
    def __init__(self, provider: str = "openai", model_name: Optional[str] = None, **kwargs):
        """
        Инициализирует Langchain адаптер
        
        Args:
            provider: Название провайдера ("openai", "anthropic", "google", "yandex", etc.)
            model_name: Название модели (если None, используется дефолтная для провайдера)
            **kwargs: Дополнительные параметры для инициализации (api_key, temperature, etc.)
        """
        self.provider = provider.lower()
        self.model_name = model_name
        self.kwargs = kwargs
        self._llm = None
        self._chat_model = None
        self._init_model()
    
    def _init_model(self):
        """Инициализирует модель в зависимости от провайдера"""
        if self.provider == "openai":
            from langchain_openai import ChatOpenAI
            api_key = self.kwargs.get('api_key') or os.getenv('OPENAI_API_KEY')
            model = self.model_name or self.kwargs.get('model', 'gpt-4o-mini')
            self._chat_model = ChatOpenAI(
                model=model,
                api_key=api_key,
                temperature=self.kwargs.get('temperature', 0.5)
            )
        elif self.provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            api_key = self.kwargs.get('api_key') or os.getenv('ANTHROPIC_API_KEY')
            model = self.model_name or self.kwargs.get('model', 'claude-3-5-sonnet-20241022')
            self._chat_model = ChatAnthropic(
                model=model,
                api_key=api_key,
                temperature=self.kwargs.get('temperature', 0.5)
            )
        elif self.provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI
            api_key = self.kwargs.get('api_key') or os.getenv('GOOGLE_API_KEY')
            model = self.model_name or self.kwargs.get('model', 'gemini-pro')
            self._chat_model = ChatGoogleGenerativeAI(
                model=model,
                google_api_key=api_key,
                temperature=self.kwargs.get('temperature', 0.5)
            )
        elif self.provider == "yandex":
            from langchain_community.chat_models import ChatYandexGPT
            api_key = self.kwargs.get('api_key') or os.getenv('YANDEX_CLOUD_API_KEY')
            folder_id = self.kwargs.get('folder_id') or os.getenv('YANDEX_CLOUD_FOLDER')
            self._chat_model = ChatYandexGPT(
                api_key=api_key,
                folder_id=folder_id,
                temperature=self.kwargs.get('temperature', 0.5)
            )
        else:
            raise ValueError(f"Неподдерживаемый провайдер: {self.provider}. "
                           f"Поддерживаются: openai, anthropic, google, yandex")
    
    def _convert_messages(self, messages: List[Dict[str, str]]):
        """Конвертирует сообщения из формата приложения в формат Langchain"""
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
        
        langchain_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            text = msg.get("text", "") or msg.get("content", "")
            
            if role == "system":
                langchain_messages.append(SystemMessage(content=text))
            elif role == "user":
                langchain_messages.append(HumanMessage(content=text))
            elif role == "assistant":
                langchain_messages.append(AIMessage(content=text))
            else:
                # По умолчанию считаем user сообщением
                langchain_messages.append(HumanMessage(content=text))
        
        return langchain_messages
    
    async def chat(self, messages: List[Dict[str, str]]) -> str:
        """Асинхронный чат через Langchain"""
        langchain_messages = self._convert_messages(messages)
        response = await self._chat_model.ainvoke(langchain_messages)
        return response.content
    
    def chat_sync(self, messages: List[Dict[str, str]]) -> (str, int):
        """Синхронный чат через Langchain"""
        langchain_messages = self._convert_messages(messages)
        response = self._chat_model.invoke(langchain_messages)
        tokens = 0
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            tokens = response.usage_metadata.get("output_tokens", 0)
        return response.content, tokens

    def chat_sync_json(self, messages: List[Dict[str, str]]) -> Tuple[str, int]:
        """
        Синхронный чат с принудительным JSON-форматом ответа.

        Для OpenAI использует response_format={"type": "json_object"} —
        API гарантирует, что ответ будет валидным JSON.
        Для других провайдеров — обычный chat_sync (JSON через промпт).
        """
        if self.provider != "openai":
            return self.chat_sync(messages)

        langchain_messages = self._convert_messages(messages)
        model_json = self._chat_model.bind(
            response_format={"type": "json_object"}
        )
        response = model_json.invoke(langchain_messages)
        tokens = 0
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            tokens = response.usage_metadata.get("output_tokens", 0)
        return response.content, tokens

    def tool_call(self, message: str, tools: List[Dict], temperature: float = 0.6, max_tokens: int = 2000) -> Tuple[Optional[Dict], int]:
        """
        Выполняет tool call через OpenAI function calling.

        Конвертирует Yandex-формат tools в OpenAI-формат, добавляя "type":"function".
        Не использует langchain_core.pydantic_v1 (удалён в langchain-core >=0.3).
        """
        from langchain_core.messages import HumanMessage

        # Yandex-формат: {"function": {...}}
        # OpenAI-формат: {"type": "function", "function": {...}}
        # bind_tools принимает OpenAI-формат напрямую — никаких Pydantic-моделей не нужно
        openai_tools = [
            {"type": "function", "function": t["function"]}
            for t in tools
            if "function" in t
        ]

        if not openai_tools:
            return None, 0

        model_with_tools = self._chat_model.bind_tools(openai_tools)
        response = model_with_tools.invoke([HumanMessage(content=message)])

        tokens = 0
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            tokens = response.usage_metadata.get("output_tokens", 0)

        if hasattr(response, "tool_calls") and response.tool_calls:
            tc = response.tool_calls[0]
            if isinstance(tc, dict):
                return tc.get("args", {}), tokens
            elif hasattr(tc, "args"):
                return tc.args, tokens

        return None, 0


def create_llm_adapter(provider: str = "yandex", **kwargs) -> LLMAdapter:
    """
    Фабрика для создания LLM адаптера
    
    Args:
        provider: Провайдер LLM ("yandex", "openai", "anthropic", "google")
        **kwargs: Дополнительные параметры для инициализации адаптера
        
    Returns:
        Экземпляр LLMAdapter
    """
    provider = provider.lower()
    
    if provider == "yandex":
        return YandexAdapter(
            folder_id=kwargs.get('folder_id'),
            api_key=kwargs.get('api_key')
        )
    elif provider in ["openai", "anthropic", "google"]:
        return LangchainAdapter(
            provider=provider,
            model_name=kwargs.get('model_name'),
            **kwargs
        )
    else:
        raise ValueError(f"Неподдерживаемый провайдер: {provider}. "
                       f"Поддерживаются: yandex, openai, anthropic, google")

