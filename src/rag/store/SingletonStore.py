from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory
)

class SingletonStore:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SingletonStore, cls).__new__(cls)
            cls._instance.store = {}
        return cls._instance

    def add_store(self, key, value):
        self.store[key] = value

    def get_store_key(self, key):
        return self.store.get(key)

    def get_store(self):
        return self.store

    def clear_store(self):
        self.store.clear()

    def get_session_history(self, session_id) -> BaseChatMessageHistory:
        if session_id not in self.store:
            self.store[session_id] = InMemoryChatMessageHistory()
        return self.store[session_id]