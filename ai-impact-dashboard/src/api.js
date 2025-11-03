import axios from "axios";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export async function predictImpact(data) {
  const response = await axios.post(`${API_BASE}/predict`, data, {
    headers: { "Content-Type": "application/json" },
    withCredentials: false,
  });
  return response.data;
}



