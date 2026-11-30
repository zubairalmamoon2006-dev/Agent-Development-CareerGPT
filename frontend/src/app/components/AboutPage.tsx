import { Card, CardContent, CardHeader, CardTitle } from './ui/card';
import { Shield, CheckCircle, XCircle, Info } from 'lucide-react';

export function AboutPage() {
  const canDo = [
    'Answer company and role queries based on historical data',
    'Show typical timelines and processes',
    'Provide preparation guidance',
    'Explain project and POR alignment trends',
    'Clarify institute processes and policies',
  ];

  const cannotDo = [
    'Does not predict individual outcomes',
    'Does not rank students or compare profiles',
    'Does not guarantee placement results',
    'Does not provide confidential company information',
    'Does not replace official Career Cell guidance',
  ];

  return (
    <div className="mx-auto max-w-[900px] px-8 py-8">
      <div className="space-y-8">
        {/* What is CareerGPT */}
        <Card className="shadow-md">
          <CardHeader>
            <div className="mb-2 flex items-center gap-2">
              <Info className="h-5 w-5 text-primary" />
              <CardTitle>What is CareerGPT</CardTitle>
            </div>
          </CardHeader>
          <CardContent>
            <p className="leading-relaxed text-gray-700">
              CareerGPT is a centralized conversational assistant designed specifically for IIT
              Bombay students to access placement and internship-related information. It
              consolidates institute-approved and publicly available data from multiple sources
              including placement blogs, portal records, Career Cell booklets, and anonymized
              resume patterns into a single, easy-to-use conversational interface. CareerGPT
              helps students make informed decisions about their career journey by providing
              reliable, data-driven insights.
            </p>
          </CardContent>
        </Card>

        {/* What CareerGPT Can Do */}
        <Card className="shadow-md">
          <CardHeader>
            <div className="mb-2 flex items-center gap-2">
              <CheckCircle className="h-5 w-5 text-green-600" />
              <CardTitle>What CareerGPT Can Do</CardTitle>
            </div>
          </CardHeader>
          <CardContent>
            <ul className="space-y-3">
              {canDo.map((item) => (
                <li key={item} className="flex items-start gap-3">
                  <div className="mt-1 h-1.5 w-1.5 flex-shrink-0 rounded-full bg-primary" />
                  <span className="text-gray-700">{item}</span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>

        {/* What CareerGPT Does Not Do */}
        <Card className="shadow-md">
          <CardHeader>
            <div className="mb-2 flex items-center gap-2">
              <XCircle className="h-5 w-5 text-red-600" />
              <CardTitle>What CareerGPT Does Not Do</CardTitle>
            </div>
          </CardHeader>
          <CardContent>
            <ul className="space-y-3">
              {cannotDo.map((item) => (
                <li key={item} className="flex items-start gap-3">
                  <div className="mt-1 h-1.5 w-1.5 flex-shrink-0 rounded-full bg-gray-400" />
                  <span className="text-gray-700">{item}</span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>

        {/* Privacy */}
        <Card className="shadow-md">
          <CardHeader>
            <div className="mb-2 flex items-center gap-2">
              <Shield className="h-5 w-5 text-primary" />
              <CardTitle>Privacy</CardTitle>
            </div>
          </CardHeader>
          <CardContent>
            <p className="leading-relaxed text-gray-700">
              CareerGPT uses only publicly available and institute-approved data sources. Resume
              repository analysis is completely anonymized with no personally identifiable
              information stored or displayed. All data patterns are aggregated to ensure
              individual privacy. We do not collect, store, or share personal student data beyond
              what is necessary for providing the service.
            </p>
          </CardContent>
        </Card>

        {/* Disclaimer */}
        <div className="rounded-lg border border-gray-200 bg-gray-50 p-6">
          <p className="text-sm leading-relaxed text-gray-600">
            <strong className="text-gray-800">Disclaimer:</strong> CareerGPT provides
            informational assistance based on historical data and trends. It is not a substitute
            for official guidance from the Career Cell or personal career counseling. Always
            verify critical information with official sources and consult with Career Cell
            advisors for personalized guidance.
          </p>
        </div>
      </div>
    </div>
  );
}
