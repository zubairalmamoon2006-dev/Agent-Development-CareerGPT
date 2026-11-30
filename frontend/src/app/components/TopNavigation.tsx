import { GraduationCap, LogOut } from 'lucide-react';
import { Avatar, AvatarFallback } from './ui/avatar';

interface TopNavigationProps {
  activeTab: 'chat' | 'sources' | 'about';
  onTabChange: (tab: 'chat' | 'sources' | 'about') => void;
}

export function TopNavigation({ activeTab, onTabChange }: TopNavigationProps) {
  return (
    <nav className="sticky top-0 z-50 border-b border-gray-200 bg-white shadow-sm">
      <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between px-8">
        {/* Logo */}
        <div className="flex items-center gap-2">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary">
            <GraduationCap className="h-6 w-6 text-white" />
          </div>
          <span className="text-xl font-semibold text-primary">CareerGPT</span>
        </div>

        {/* Menu Items */}
        <div className="flex items-center gap-8">
          <button
            onClick={() => onTabChange('chat')}
            className={`transition-colors ${
              activeTab === 'chat'
                ? 'font-medium text-primary'
                : 'text-gray-600 hover:text-primary'
            }`}
          >
            Chat
          </button>
          <button
            onClick={() => onTabChange('sources')}
            className={`transition-colors ${
              activeTab === 'sources'
                ? 'font-medium text-primary'
                : 'text-gray-600 hover:text-primary'
            }`}
          >
            Data Sources
          </button>
          <button
            onClick={() => onTabChange('about')}
            className={`transition-colors ${
              activeTab === 'about'
                ? 'font-medium text-primary'
                : 'text-gray-600 hover:text-primary'
            }`}
          >
            About
          </button>
        </div>

        {/* User Avatar and Logout */}
        <div className="flex items-center gap-3">
          <Avatar className="h-9 w-9">
            <AvatarFallback className="bg-primary/10 text-primary">
              IU
            </AvatarFallback>
          </Avatar>
          <button className="flex items-center gap-2 text-sm text-gray-600 hover:text-primary transition-colors">
            <LogOut className="h-4 w-4" />
            <span>Logout</span>
          </button>
        </div>
      </div>
    </nav>
  );
}
