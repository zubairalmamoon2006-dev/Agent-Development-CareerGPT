import { useState } from 'react';
import { TopNavigation } from './components/TopNavigation';
import { ChatSidebar } from './components/ChatSidebar';
import { ChatArea } from './components/ChatArea';
import { DataSourcesPage } from './components/DataSourcesPage';
import { AboutPage } from './components/AboutPage';

export default function App() {
  const [activeTab, setActiveTab] = useState<'chat' | 'sources' | 'about'>('chat');
  const [recentQuestions, setRecentQuestions] = useState<string[]>([]);
  const [selectedTopic, setSelectedTopic] = useState<string>('');

  const handleQuestionAsked = (question: string) => {
    setRecentQuestions((prev) => {
      const updated = [question, ...prev.filter((q) => q !== question)].slice(0, 5);
      return updated;
    });
  };

  const handleTopicClick = (topic: string) => {
    setSelectedTopic(topic);
    setActiveTab('chat');
  };

  return (
    <div className="min-h-screen bg-background">
      <TopNavigation activeTab={activeTab} onTabChange={setActiveTab} />

      {activeTab === 'chat' && (
        <div className="flex h-[calc(100vh-4rem)]">
          <ChatSidebar onTopicClick={handleTopicClick} recentQuestions={recentQuestions} />
          <ChatArea onQuestionAsked={handleQuestionAsked} selectedTopic={selectedTopic} />
        </div>
      )}

      {activeTab === 'sources' && <DataSourcesPage />}

      {activeTab === 'about' && <AboutPage />}
    </div>
  );
}