import { FileText, Database, BookOpen, Users, FileCheck, Clock } from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from './ui/card';
import { Badge } from './ui/badge';
import { Separator } from './ui/separator';

interface ChatSidebarProps {
  onTopicClick: (topic: string) => void;
  recentQuestions: string[];
}

export function ChatSidebar({ onTopicClick, recentQuestions }: ChatSidebarProps) {
  const dataSources = [
    { icon: FileText, label: 'Blogs' },
    { icon: Database, label: 'Placement Portal' },
    { icon: BookOpen, label: 'Career Cell Booklets' },
    { icon: Users, label: 'Resume Repository' },
    { icon: FileCheck, label: 'Institute Policies' },
  ];

  const suggestedTopics = [
    'Companies & Roles',
    'Timelines & Process',
    'Preparation & Skills',
    'Projects & POR Alignment',
    'Institute Rules',
  ];

  return (
    <div className="w-80 flex-shrink-0 space-y-6 p-6">
      {/* Data Scope Card */}
      <Card className="shadow-md">
        <CardHeader>
          <CardTitle className="text-base">Data Scope</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-sm text-gray-600 leading-relaxed">
            CareerGPT uses institute approved and publicly available data including
            placement and internship blogs, placement portal records, Career Cell
            booklets, and anonymized resume repository patterns.
          </p>
          <div className="flex flex-wrap gap-2">
            {dataSources.map((source) => (
              <Badge
                key={source.label}
                variant="secondary"
                className="flex items-center gap-1.5 bg-primary/5 text-primary hover:bg-primary/10"
              >
                <source.icon className="h-3 w-3" />
                <span className="text-xs">{source.label}</span>
              </Badge>
            ))}
          </div>
        </CardContent>
      </Card>

      <Separator />

      {/* Suggested Topics Card */}
      <Card className="shadow-md">
        <CardHeader>
          <CardTitle className="text-base">Suggested Topics</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex flex-wrap gap-2">
            {suggestedTopics.map((topic) => (
              <button
                key={topic}
                onClick={() => onTopicClick(topic)}
                className="rounded-full bg-gray-100 px-3 py-1.5 text-sm text-gray-700 transition-colors hover:bg-primary/10 hover:text-primary"
              >
                {topic}
              </button>
            ))}
          </div>
        </CardContent>
      </Card>

      <Separator />

      {/* Recent Questions Card */}
      <Card className="shadow-md">
        <CardHeader>
          <CardTitle className="text-base">Recent Questions</CardTitle>
        </CardHeader>
        <CardContent>
          {recentQuestions.length === 0 ? (
            <p className="text-sm text-gray-500">No recent questions yet.</p>
          ) : (
            <div className="space-y-3">
              {recentQuestions.map((question, index) => (
                <button
                  key={index}
                  onClick={() => onTopicClick(question)}
                  className="flex w-full items-start gap-2 rounded-lg p-2 text-left text-sm text-gray-600 transition-colors hover:bg-gray-50"
                >
                  <Clock className="mt-0.5 h-4 w-4 flex-shrink-0 text-gray-400" />
                  <span className="line-clamp-2">{question}</span>
                </button>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
