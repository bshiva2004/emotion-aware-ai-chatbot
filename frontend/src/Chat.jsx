import { useState, useEffect, useRef } from "react";

function Chat() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [image, setImage] = useState(null);
  const [isTyping, setIsTyping] = useState(false);

  const bottomRef = useRef(null);

  // 🔽 Auto-scroll
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isTyping]);

  // ==============================
  // SEND TEXT (or text + image)
  // ==============================
  const sendMessage = async () => {
    if (!input.trim() && !image) return;

    const userText = input;

    // Show user text immediately
    if (userText.trim()) {
      setMessages((prev) => [
        ...prev,
        { sender: "user", text: userText },
      ]);
    }

    setInput("");
    setIsTyping(true);

    try {
      const formData = new FormData();

      if (userText.trim()) {
        formData.append("text", userText);
      }

      if (image) {
        formData.append("image", image);
      }

      const res = await fetch("http://127.0.0.1:5000/chat", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      setIsTyping(false);
      setImage(null);

      setMessages((prev) => [
        ...prev,
        { sender: "bot", text: data.reply },
      ]);
    } catch (err) {
      setIsTyping(false);
      setMessages((prev) => [
        ...prev,
        { sender: "bot", text: "⚠️ Server error. Please try again." },
      ]);
    }
  };

  // ==============================
  // SEND IMAGE ONLY (AUTO)
  // ==============================
  const sendImageOnly = async (file) => {
    setIsTyping(true);

    try {
      const formData = new FormData();
      formData.append("image", file);

      const res = await fetch("http://127.0.0.1:5000/chat", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      setIsTyping(false);
      setImage(null);

      setMessages((prev) => [
        ...prev,
        { sender: "bot", text: data.reply },
      ]);
    } catch (err) {
      setIsTyping(false);
      setMessages((prev) => [
        ...prev,
        { sender: "bot", text: "⚠️ Image processing failed." },
      ]);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter") sendMessage();
  };

  return (
    <div className="chat-wrapper">
      {/* 🧠 Messages */}
      <div className="messages">
        {messages.map((msg, i) => (
          <div key={i} className={`message ${msg.sender}`}>
            <div className="bubble">{msg.text}</div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {/* 🤖 Typing Indicator */}
      {isTyping && (
        <div className="typing-indicator">
          <span></span>
          <span></span>
          <span></span>
        </div>
      )}

      {/* ⌨️ Input */}
      <div className="input-box">
        {/* 📷 Image Upload */}
        <label className="image-upload">
          📷
          <input
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => {
              const file = e.target.files[0];
              if (file) {
                sendImageOnly(file); // 🚀 auto-send image
              }
            }}
          />
        </label>

        <input
          type="text"
          value={input}
          placeholder="Type a message..."
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
        />

        <button onClick={sendMessage}>Send</button>
      </div>
    </div>
  );
}

export default Chat;
