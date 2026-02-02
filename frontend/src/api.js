// src/api.js
export async function sendMessage(text, imageFile = null) {
  const formData = new FormData();
  formData.append("text", text);

  if (imageFile) {
    formData.append("image", imageFile);
  }

  const response = await fetch("http://127.0.0.1:5000/chat", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error("Server error");
  }

  return await response.json();
}
