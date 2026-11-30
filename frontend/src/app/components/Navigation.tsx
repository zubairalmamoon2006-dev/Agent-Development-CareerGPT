import { Avatar, AvatarFallback } from "./ui/avatar";
import { Button } from "./ui/button";
import { LogOut } from "lucide-react";

interface NavigationProps {
  currentPage: string;
  onNavigate: (page: string) => void;
}

export function Navigation({ currentPage, onNavigate }: NavigationProps) {
  return (
    <nav className="sticky top-0 z-50 bg-white border-b border-gray-200 shadow-sm">
      <div className="max-w-[1440px] mx-auto px-8 h-16 flex items-center justify-between">
        {/* Logo */}
        <div className="flex items-center gap-8">
          <button 
            onClick={() => onNavigate("chat")}
            className="text-xl font-semibold text-[#1a2b4a] hover:text-[#e07a3f] transition-colors"
          >
            CareerGPT
          </button>
          
          {/* Menu Items */}
          <div className="flex items-center gap-6">
            <button
              onClick={() => onNavigate("chat")}
              className={`text-sm transition-colors ${
                currentPage === "chat"
                  ? "text-[#1a2b4a] font-medium"
                  : "text-gray-600 hover:text-[#1a2b4a]"
              }`}
            >
              Chat
            </button>
            <button
              onClick={() => onNavigate("sources")}
              className={`text-sm transition-colors ${
                currentPage === "sources"
                  ? "text-[#1a2b4a] font-medium"
                  : "text-gray-600 hover:text-[#1a2b4a]"
              }`}
            >
              Data Sources
            </button>
            <button
              onClick={() => onNavigate("about")}
              className={`text-sm transition-colors ${
                currentPage === "about"
                  ? "text-[#1a2b4a] font-medium"
                  : "text-gray-600 hover:text-[#1a2b4a]"
              }`}
            >
              About
            </button>
          </div>
        </div>

        {/* Right side - User Avatar + Logout */}
        <div className="flex items-center gap-3">
          <Avatar className="h-9 w-9">
            <AvatarFallback className="bg-[#1a2b4a] text-white text-sm">
              IB
            </AvatarFallback>
          </Avatar>
          <Button
            variant="ghost"
            size="sm"
            className="text-gray-600 hover:text-[#1a2b4a] hover:bg-gray-100"
          >
            <LogOut className="h-4 w-4 mr-2" />
            Logout
          </Button>
        </div>
      </div>
    </nav>
  );
}
