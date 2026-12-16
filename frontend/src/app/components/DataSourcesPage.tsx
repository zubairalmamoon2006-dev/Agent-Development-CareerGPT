import { Briefcase, Building2, FileText, Database, BookOpen, Users, FileCheck, RefreshCw } from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from './ui/card';
import { Badge } from './ui/badge';

export function DataSourcesPage() {
  const dataSources = [
    {
      icon: FileText,
      title: 'Placement & Internship Blogs',
      description:
        'Student-authored blogs documenting their placement and internship experiences, including interview processes, preparation strategies, and company-specific insights.',
      frequency: 'Updated continuously',
    },
    {
      icon: Database,
      title: 'Placement Portal Records',
      description:
        'Historical placement data including company visits, roles offered, selection processes, and compensation trends across various departments and programs.',
      frequency: 'Updated after each placement season',
    },
    {
      icon: Briefcase,
      title: 'Internship Postings 2026-27',
      description:
        'Current-season internship postings from the placement portal and company documents: roles, stipends by program, CPI cutoffs, eligible departments, selection process and application deadlines.',
      frequency: 'Updated as new postings open',
    },
    {
      icon: Building2,
      title: 'Placement Postings 2026-27',
      description:
        'Current-season full-time job postings from the placement portal and company documents: roles, CTC, locations, CPI cutoffs, eligible departments, selection process and application deadlines.',
      frequency: 'Updated as new postings open',
    },
    {
      icon: BookOpen,
      title: 'Career Cell Booklets',
      description:
        'Official Career Cell publications containing placement statistics, company profiles, preparation guides, and institute-approved career resources.',
      frequency: 'Updated annually',
    },
    {
      icon: Users,
      title: 'Resume Repository (Anonymized)',
      description:
        'Anonymized analysis of successful resumes showing common patterns in project descriptions, skills, and formatting that led to placement success.',
      frequency: 'Updated periodically',
    },
    {
      icon: FileCheck,
      title: 'Institute Rules & Policies',
      description:
        'Official placement and internship policies, eligibility criteria, application limits, and procedural guidelines as defined by the institute.',
      frequency: 'Updated as needed',
    },
  ];

  return (
    <div className="mx-auto max-w-[1200px] px-8 py-8">
      {/* Banner */}
      <div className="mb-8 rounded-lg bg-primary/5 p-6 text-center">
        <div className="mb-2 flex items-center justify-center gap-2">
          <RefreshCw className="h-5 w-5 text-primary" />
          <p className="text-primary">
            CareerGPT is continuously updated as new booklets, blogs, and records become
            available.
          </p>
        </div>
      </div>

      {/* Data Sources Grid */}
      <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
        {dataSources.map((source) => (
          <Card key={source.title} className="shadow-md transition-shadow hover:shadow-lg">
            <CardHeader>
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-lg bg-primary/10">
                <source.icon className="h-6 w-6 text-primary" />
              </div>
              <CardTitle className="text-lg">{source.title}</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <p className="text-sm leading-relaxed text-gray-600">{source.description}</p>
              <Badge variant="secondary" className="bg-accent/10 text-accent">
                {source.frequency}
              </Badge>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
