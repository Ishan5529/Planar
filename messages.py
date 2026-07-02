class Messages:
    def __init__(self):
        self.messages = []

    def __add_message(self, message, role):
        self.messages.append({"role": role, "content": message})

    def get_messages(self, role=None):
        """
        Get messages filtered by role if provided, otherwise return all messages.
        """
        if role:
            return [msg for msg in self.messages if msg["role"] == role]
        return self.messages
    
    def AIResponse(self, message):
        """
        Add a message from the AI assistant.
        """
        self.__add_message(message, "assistant")

    def UserMessage(self, message):
        """
        Add a message from the user.
        """
        self.__add_message(message, "user")

    def SystemMessage(self, message):
        """
        Add a message from the system.
        """
        self.__add_message(message, "system")

    def ToolMessage(self, message):
        """
        Add a message from a tool.
        """
        self.__add_message(message, "tool")

    def clear_messages(self):
        """
        Clear all messages.
        """
        self.messages = []
    
    def pop_message(self):
        """
        Remove and return the last message.
        """
        if self.messages:
            return self.messages.pop()
        return None
    
    def add_messages(self, messages):
        """
        Add multiple messages at once. Each message should be a dictionary with 'role' and 'content'.
        """
        for msg in messages:
            if "role" in msg and "content" in msg:
                self.__add_message(msg["content"], msg["role"])