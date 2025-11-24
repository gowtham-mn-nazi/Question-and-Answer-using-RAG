import React, { useState, useEffect, useRef } from "react";
import { v4 as uuidv4 } from "uuid";

const BACKEND = import.meta.env.VITE_BACKEND_URL || "http://localhost:5000";

const Home = () => {
  const [answer, setAnswer] = useState("");
  const [citations, setCitations] = useState([]);
  const [history, setHistory] = useState([]);
  const [tab, setTab] = useState("answer");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [model, setModel] = useState("llama3:8b");
  const [question, setQuestion] = useState("");
  const [selectedFileName, setSelectedFileName] = useState("");

  const fileRef = useRef(null);

  // Unique session ID
  const [sessionId] = useState(() => {
    const saved = localStorage.getItem("sessionId");
    if (saved) return saved;
    const newId = uuidv4();
    localStorage.setItem("sessionId", newId);
    return newId;
  });

  // Load chat history
  const loadHistory = async () => {
    try {
      const res = await fetch(`${BACKEND}/history`);
      const data = await res.json();
      setHistory(Array.isArray(data.messages) ? data.messages : []);
    } catch (err) {
      console.error("History error:", err);
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  // Upload file
  const handleUpload = async () => {
    const file = fileRef.current?.files?.[0];
    if (!file) return alert("Please select a document!");

    const formData = new FormData();
    formData.append("file", file);

    setUploading(true);

    try {
      const res = await fetch(`${BACKEND}/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();

      if (res.ok && data.success) {
        alert("Document processed successfully!");
        await loadHistory();
      } else {
        alert("Upload failed: " + (data.error || "Unknown error"));
      }
    } catch (err) {
      alert("Cannot reach backend.");
    } finally {
      setUploading(false);
    }
  };

  // Ask RAG question
  const handleAsk = async () => {
    const q = question.trim();
    if (!q) return alert("Enter a question!");

    setLoading(true);
    setAnswer("");
    setCitations([]);

    try {
      const res = await fetch(`${BACKEND}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, model, session_id: sessionId }),
      });

      const data = await res.json();

      if (!res.ok) {
        setAnswer("Error: " + (data.error || "Server error"));
      } else {
        setAnswer(data.answer || "No answer.");

        // Normalize citation images
        const norm = (data.citations || []).map((c) => {
          const imgs = (c.images || []).map((img) => {
            const filename = img.path?.split("/").pop();
            return {
              ...img,
              url: img.url || `${BACKEND}/uploads/${filename}`,
            };
          });
          return { ...c, images: imgs };
        });

        setCitations(norm);
        await loadHistory();
      }
    } catch (err) {
      setAnswer("Could not connect to backend.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-900 text-white px-4 py-6 flex justify-center">
      <div className="w-full max-w-7xl bg-gray-800/60 rounded-xl shadow-xl p-6 flex gap-4 overflow-hidden">

        {/* LEFT PANEL (FIXED) */}
        <div className="w-1/3 bg-gray-900/40 rounded-xl border border-gray-700 p-5 space-y-6 shadow-md overflow-hidden">

          <h2 className="text-xl font-semibold text-center text-teal-400 tracking-wide">
            Simple RAG – Q/A System
          </h2>

          {/* Model Selector */}
          <div>
            <label className="text-sm text-gray-300">Choose Model</label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg p-2 mt-1 text-sm"
            >
              <option value="llama3:8b">Llama 3 — 8B</option>
              <option value="llama3">Llama 3 (Full)</option>
              <option value="mistral:latest">Mistral</option>
            </select>
          </div>

          {/* Upload */}
          <div>
            <label className="text-sm text-gray-300">Upload Document</label>
            <input
              ref={fileRef}
              type="file"
              accept=".pdf,.doc,.docx,.txt,.ppt,.pptx,.jpg,.jpeg,.png,.webp"
              className="w-full p-2 bg-gray-800 border border-gray-700 rounded-lg text-sm"
              onChange={(e) =>
                setSelectedFileName(e.target.files[0]?.name || "")
              }
            />

            {selectedFileName && (
              <p className="text-xs text-gray-400 mt-1">Selected: {selectedFileName}</p>
            )}
          </div>

          <button
            onClick={handleUpload}
            disabled={uploading}
            className={`w-full py-2 rounded-lg font-semibold text-sm ${
              uploading ? "bg-gray-600" : "bg-teal-600 hover:bg-teal-500"
            }`}
          >
            {uploading ? "Uploading..." : "Upload"}
          </button>

          {/* Ask Question */}
          <div>
            <label className="text-sm text-gray-300">Ask a Question</label>
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Type your question..."
              className="w-full h-[150px] p-2 bg-gray-800 border border-gray-700 rounded-lg text-sm resize-none"
            />
          </div>

          <button
            onClick={handleAsk}
            disabled={loading}
            className={`w-full py-2 rounded-lg font-semibold text-sm ${
              loading ? "bg-gray-600" : "bg-teal-600 hover:bg-teal-500"
            }`}
          >
            {loading ? "Thinking..." : "Get Answer"}
          </button>
        </div>

        {/* RIGHT PANEL (SCROLLABLE ONLY) */}
        <div className="w-2/3 bg-gray-900/40 rounded-xl border border-gray-700 p-5 flex flex-col overflow-y-auto max-h-[calc(100vh-60px)]">

          {/* Tabs */}
          <div className="flex gap-3 border-b border-gray-700 pb-2 mb-4">
            <button
              onClick={() => setTab("answer")}
              className={`px-4 py-2 rounded ${
                tab === "answer" ? "bg-teal-600" : "bg-gray-700"
              }`}
            >
              Answer
            </button>
            <button
              onClick={() => setTab("history")}
              className={`px-4 py-2 rounded ${
                tab === "history" ? "bg-teal-600" : "bg-gray-700"
              }`}
            >
              Chat History
            </button>
          </div>

          {/* ANSWER TAB */}
          {tab === "answer" && (
            <div className="space-y-5">

              <div className="bg-gray-800/50 border border-gray-700 p-4 rounded-lg min-h-[470px] text-sm text-gray-300 whitespace-pre-wrap">
                {loading ? "Generating answer..." : answer || "No answer yet."}
              </div>

              {citations.length > 0 && (
                <div className="space-y-4">
                  <h4 className="text-teal-300 font-semibold">Sources Used:</h4>

                  {citations.map((c, i) => (
                    <div key={i} className="bg-gray-800/40 border border-gray-700 p-4 rounded-lg">
                      <p className="text-xs text-gray-400">
                        <b>File:</b> {c.source}
                      </p>

                      <p className="text-xs text-gray-400 mb-2">
                        <b>Words:</b> {c.start_word} — {c.end_word}
                      </p>

                      <p className="text-sm text-gray-300">{c.preview}</p>

                      {c.images?.length > 0 && (
                        <div className="mt-3 grid grid-cols-2 gap-3">
                          {c.images.map((img, j) => (
                            <div key={j}>
                              <img
                                src={img.url}
                                className="rounded-lg border border-gray-700 max-h-40 object-contain"
                                alt=""
                              />
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}

            </div>
          )}

          {/* CHAT HISTORY TAB */}
          {tab === "history" && (
            <div className="space-y-4">
              {history.length === 0 && <p>No chat history yet.</p>}

              {history.map((msg, i) => (
                <div
                  key={i}
                  className={`p-3 rounded-lg ${
                    msg.role === "user"
                      ? "bg-blue-900/40 border border-blue-700"
                      : "bg-green-900/40 border border-green-700"
                  }`}
                >
                  <p className="text-xs text-gray-400">{msg.role}</p>
                  <p className="text-sm text-gray-200">{msg.text}</p>
                  <p className="text-[10px] text-gray-500">
                    {msg.created_at ? new Date(msg.created_at).toLocaleString() : ""}
                  </p>
                </div>
              ))}
            </div>
          )}

        </div>
      </div>
    </div>
  );
};

export default Home;
