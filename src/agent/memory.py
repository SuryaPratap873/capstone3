"""
Agent memory management for maintaining conversation context.
"""
from typing import List, Dict, Any
from datetime import datetime
from dataclasses import dataclass, asdict
import json


@dataclass
class Message:
    """Represents a message in agent memory."""
    role: str  # 'user', 'agent', 'system'
    content: str
    timestamp: str
    context_type: str = 'general'  # 'analysis', 'finding', 'recommendation'


class AgentMemory:
    """Memory management for agent context and session history."""
    
    def __init__(self, max_messages: int = 100):
        """
        Initialize agent memory.
        
        Args:
            max_messages: Maximum messages to retain (FIFO when exceeded)
        """
        self.messages: List[Message] = []
        self.max_messages = max_messages
        self.context: Dict[str, Any] = {}
        self.session_id: str = str(datetime.now().timestamp())
    
    def add_message(
        self,
        role: str,
        content: str,
        context_type: str = 'general'
    ) -> None:
        """
        Add message to memory.
        
        Args:
            role: 'user', 'agent', or 'system'
            content: Message content
            context_type: Type of context for the message
        """
        message = Message(
            role=role,
            content=content,
            timestamp=datetime.now().isoformat(),
            context_type=context_type
        )
        self.messages.append(message)
        
        # Maintain max message limit
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
    
    def get_conversation_history(self, limit: int = None) -> List[Dict]:
        """
        Get conversation history for LLM context.
        
        Args:
            limit: Number of recent messages to return
        
        Returns:
            List of messages formatted for LLM
        """
        messages = self.messages if limit is None else self.messages[-limit:]
        return [
            {'role': msg.role, 'content': msg.content}
            for msg in messages
        ]
    
    def set_context(self, key: str, value: Any) -> None:
        """Store context information for agent reasoning."""
        self.context[key] = value
    
    def get_context(self, key: str) -> Any:
        """Retrieve stored context."""
        return self.context.get(key)
    
    def clear_context(self) -> None:
        """Clear all stored context."""
        self.context = {}
    
    def get_analysis_summary(self) -> str:
        """
        Generate summary of analysis messages for agent context.
        
        Returns:
            String summary of recent analyses
        """
        analysis_messages = [
            msg for msg in self.messages
            if msg.context_type in ['analysis', 'finding']
        ]
        
        summary_parts = []
        for msg in analysis_messages[-10:]:  # Last 10 analyses
            summary_parts.append(f"[{msg.timestamp}] {msg.content[:200]}...")
        
        return "\n".join(summary_parts) if summary_parts else "No prior analyses."
    
    def save_session(self, filepath: str) -> None:
        """
        Save session to file for persistence.
        
        Args:
            filepath: Path to save session JSON
        """
        session_data = {
            'session_id': self.session_id,
            'messages': [asdict(msg) for msg in self.messages],
            'context': self.context
        }
        
        with open(filepath, 'w') as f:
            json.dump(session_data, f, indent=2)
    
    def load_session(self, filepath: str) -> None:
        """
        Load session from file.
        
        Args:
            filepath: Path to load session JSON from
        """
        with open(filepath, 'r') as f:
            session_data = json.load(f)
        
        self.session_id = session_data['session_id']
        self.context = session_data['context']
        
        self.messages = [
            Message(
                role=msg['role'],
                content=msg['content'],
                timestamp=msg['timestamp'],
                context_type=msg.get('context_type', 'general')
            )
            for msg in session_data['messages']
        ]
