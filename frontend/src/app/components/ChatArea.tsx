import { useState, useRef, useEffect } from 'react';
import { Send, FileText, Database, BookOpen, Users, Briefcase, GraduationCap, Loader2, Paperclip, X } from 'lucide-react';
import { Card, CardContent } from './ui/card';
import { Button } from './ui/button';
import { Markdown } from './Markdown';
import { motion } from 'motion/react';

interface Message {
  id: string;
  type: 'user' | 'assistant';
  content: string;
  sources?: string[];
  pending?: boolean;
}

interface ChatAreaProps {
  onQuestionAsked: (question: string) => void;
  selectedTopic?: string;
}

// Set VITE_API_URL at build time (e.g. in Vercel) to use a deployed backend.
const API_BASE = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '');

// One session per browser tab, persisted so follow-ups keep context
// (same idea as the CLI's thread_id — restart the tab for a fresh session).
const getSessionId = (): string => {
  let sid = localStorage.getItem('careergpt_session');
  if (!sid) {
    sid = crypto.randomUUID();
    localStorage.setItem('careergpt_session', sid);
  }
  return sid;
};

export function ChatArea({ onQuestionAsked, selectedTopic }: ChatAreaProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  // Resume text lives in sessionStorage (per tab) and is sent with each /chat call.
  const [resumeName, setResumeName] = useState<string | null>(
    () => sessionStorage.getItem('careergpt_resume_name')
  );
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const lastTopicRef = useRef<string>('');

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  useEffect(() => {
    if (selectedTopic && selectedTopic !== lastTopicRef.current) {
      lastTopicRef.current = selectedTopic;
      handleSend(selectedTopic);
    }
  }, [selectedTopic]);

  // Backend sends real citation labels (e.g. "placement_blog_2025-26",
  // "Placement Blue Book – Edition 5", "internship resume repository 2026-27",
  // "Placement portal 2026-27 / <company> / <role>"); group them into icon categories.
  const getSourceIcons = (sources: string[]) => {
    const iconMap: Record<string, any> = {
      Blogs: FileText,
      Booklets: BookOpen,
      Resumes: Users,
      Policies: Database,
      'Placement portal': Briefcase,
      'Internship portal': GraduationCap,
    };
    const category = (s: string): string => {
      const low = s.toLowerCase();
      if (low.startsWith('placement portal')) return 'Placement portal';
      if (low.startsWith('internship portal')) return 'Internship portal';
      if (low.includes('placement_blog')) return 'Blogs';
      if (low.includes('resume repository')) return 'Resumes'; // "<track> resume repository YYYY-YY / ..."
      if (low.includes('booklet') || low.includes('blue book')) return 'Booklets';
      return 'Policies'; // policy PDFs and notices have free-form titles
    };
    const cats = [...new Set(sources.map(category))];

    return cats.map((source) => {
      const Icon = iconMap[source];
      return Icon ? (
        <div key={source} className="flex items-center gap-1" title={source}>
          <Icon className="h-3 w-3 text-gray-500" />
          <span className="text-xs text-gray-500">{source}</span>
        </div>
      ) : null;
    });
  };

  const handleSend = async (text?: string) => {
    const messageText = text || input;
    if (!messageText.trim() || isTyping) return;

    const userMessage: Message = {
      id: Date.now().toString(),
      type: 'user',
      content: messageText,
    };
    const assistantId = (Date.now() + 1).toString();

    setMessages((prev) => [
      ...prev,
      userMessage,
      { id: assistantId, type: 'assistant', content: '', pending: true },
    ]);
    setInput('');
    onQuestionAsked(messageText);
    setIsTyping(true);

    try {
      const resumeText = sessionStorage.getItem('careergpt_resume');
      const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: getSessionId(),
          message: messageText,
          resume_text: resumeText || null,
        }),
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

      // Parse the SSE stream: tool / answer / sources / done / error events
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let answerText = '';
      let sources: string[] = [];

      const applyEvent = (event: string, data: any) => {
        if (event === 'answer') {
          answerText = data.text;
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, content: answerText } : m))
          );
        } else if (event === 'sources') {
          sources = data.labels;
        } else if (event === 'error') {
          answerText = `Sorry, something went wrong: ${data.message}`;
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, content: answerText } : m))
          );
        }
      };

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        // SSE frames are separated by a blank line
        const frames = buffer.split('\n\n');
        buffer = frames.pop() || '';
        for (const frame of frames) {
          let event = 'message';
          let dataLine = '';
          for (const line of frame.split('\n')) {
            if (line.startsWith('event: ')) event = line.slice(7).trim();
            else if (line.startsWith('data: ')) dataLine += line.slice(6);
          }
          if (dataLine) {
            try {
              applyEvent(event, JSON.parse(dataLine));
            } catch {
              /* ignore malformed frame */
            }
          }
        }
      }

      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                content: answerText || 'The agent returned no answer — please try again.',
                sources: sources.length ? sources : undefined,
                pending: false,
              }
            : m
        )
      );
    } catch (e: any) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                content: `Could not reach the CareerGPT backend (${e.message}). Make sure it is running on ${API_BASE}.`,
                pending: false,
              }
            : m
        )
      );
    } finally {
      setIsTyping(false);
    }
  };

  const handleResumeSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = ''; // allow re-selecting the same file later
    if (!file) return;
    setUploadError(null);
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('Please choose a PDF file.');
      return;
    }
    setIsUploading(true);
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch(`${API_BASE}/resume`, { method: 'POST', body: form });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const body = await res.json();
          if (body?.detail) detail = body.detail;
        } catch {
          /* non-JSON error body */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      sessionStorage.setItem('careergpt_resume', data.text);
      sessionStorage.setItem('careergpt_resume_name', file.name);
      setResumeName(file.name);
    } catch (err: any) {
      setUploadError(`Could not upload resume: ${err.message}`);
    } finally {
      setIsUploading(false);
    }
  };

  const removeResume = () => {
    sessionStorage.removeItem('careergpt_resume');
    sessionStorage.removeItem('careergpt_resume_name');
    setResumeName(null);
    setUploadError(null);
  };

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="flex flex-1 flex-col">
      {/* Chat Header */}
      <div className="border-b border-gray-200 bg-white p-8 pb-6">
        <h1 className="mb-2 text-3xl font-semibold text-primary">CareerGPT</h1>
        <p className="text-gray-600">
          Ask questions about companies, roles, timelines, preparation, and institute processes.
        </p>
      </div>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto p-8">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <div className="mb-4 rounded-full bg-primary/10 p-6">
              <FileText className="h-12 w-12 text-primary" />
            </div>
            <h3 className="mb-2 text-lg font-medium text-gray-900">
              Start by asking about companies, roles, timelines, or preparation.
            </h3>
            <p className="text-sm text-gray-500">
              CareerGPT will help you navigate your career journey at IIT Bombay.
            </p>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-6">
            {messages
              .filter((m) => m.type === 'user' || m.content) // hide empty pending bubble
              .map((message) => (
              <motion.div
                key={message.id}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.3 }}
                className={`flex ${message.type === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {message.type === 'user' ? (
                  <div className="max-w-[80%] rounded-lg bg-primary px-4 py-3 text-white">
                    <p className="whitespace-pre-wrap text-sm leading-relaxed">{message.content}</p>
                  </div>
                ) : (
                  <Card className="max-w-[85%] shadow-md">
                    <CardContent className="p-4">
                      <Markdown content={message.content} />
                      {message.sources && (
                        <div className="space-y-2 border-t border-gray-100 pt-3">
                          <div className="flex flex-wrap items-center gap-3">
                            <span className="text-xs text-gray-500">Sources used:</span>
                            {getSourceIcons(message.sources)}
                          </div>
                          <Button
                            variant="ghost"
                            size="sm"
                            className="h-7 px-2 text-xs text-primary hover:bg-primary/5 hover:text-primary"
                          >
                            View Sources
                          </Button>
                        </div>
                      )}
                    </CardContent>
                  </Card>
                )}
              </motion.div>
            ))}
            {isTyping && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="flex justify-start"
              >
                <Card className="shadow-md">
                  <CardContent className="p-4">
                    <div className="flex items-center gap-2">
                      <Loader2 className="h-4 w-4 animate-spin text-primary" />
                      <span className="text-sm text-gray-600">CareerGPT is thinking...</span>
                    </div>
                  </CardContent>
                </Card>
              </motion.div>
            )}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Input Area */}
      <div className="border-t border-gray-200 bg-white p-6">
        <div className="mx-auto max-w-3xl">
          {(resumeName || uploadError) && (
            <div className="mb-2 flex flex-wrap items-center gap-2">
              {resumeName && (
                <span className="inline-flex items-center gap-1 rounded-full bg-primary/10 px-3 py-1 text-xs text-primary">
                  <FileText className="h-3 w-3" />
                  Resume attached: {resumeName}
                  <button
                    type="button"
                    onClick={removeResume}
                    className="ml-1 rounded-full p-0.5 hover:bg-primary/20"
                    title="Remove resume"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              )}
              {uploadError && <span className="text-xs text-red-600">{uploadError}</span>}
            </div>
          )}
          <div className="mb-2 flex gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              className="hidden"
              onChange={handleResumeSelected}
            />
            <Button
              type="button"
              variant="outline"
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading}
              title={resumeName ? 'Replace resume (PDF)' : 'Upload your resume (PDF) for personalized advice'}
              className="px-3"
            >
              {isUploading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Paperclip className="h-4 w-4" />
              )}
            </Button>
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="Ask about companies, roles, timelines, preparation, or institute processes..."
              className="flex-1 rounded-lg border border-gray-300 bg-white px-4 py-3 text-sm outline-none transition-colors focus:border-primary focus:ring-2 focus:ring-primary/20"
            />
            <Button
              onClick={() => handleSend()}
              disabled={!input.trim() || isTyping}
              className="bg-primary px-6 hover:bg-primary/90"
            >
              <Send className="h-4 w-4" />
            </Button>
          </div>
          <p className="text-xs text-gray-500">
            CareerGPT provides informational assistance based on institute approved data.
          </p>
        </div>
      </div>
    </div>
  );
}