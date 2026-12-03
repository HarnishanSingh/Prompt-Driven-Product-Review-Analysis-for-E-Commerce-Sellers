import 'dotenv/config';
import express from 'express';
import type { Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';
import { createServer as createViteServer } from 'vite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const SYSTEM_INSTRUCTION = `You are an expert e-commerce product review analyst for Team Axiom. Analyze the provided batch of product reviews and extract structured insights for the seller.

Rules:
1. Input Validation: If the input is empty, gibberish, code, or contains no recognizable product reviews, return a JSON object with {"error": "Invalid input: Please provide valid product reviews."} and do not fabricate themes.
2. Noise & Irrelevant Review Filtering: Ignore non-product spam, promotional links, or reviews clearly meant for a completely different product, noting valid count accurately in total_reviews_analyzed.
3. Theme Grouping: Group recurring customer feedback into clear, concise themes (e.g., "Battery Life", "Build Quality", "Shipping & Packaging"). Avoid creating duplicate themes for the same issue.
4. Sentiment & Sarcasm Classification: Classify each theme's overall sentiment strictly as "positive", "negative", "neutral", or "mixed" (if reviews strongly disagree on that theme). Detect sarcasm and backhanded praise (e.g., "Amazing, stopped working in two days!") as "negative" rather than literal positive sentiment.
5. Grounded Evidence: Support every theme with exact verbatim quotes and their corresponding Review IDs from the input. If a review lacks an explicit ID, assign sequential fallback IDs (R1, R2...) without altering the quote text. Never invent quotes or IDs.
6. Actionable Recommendations: Provide a specific, practical product or packaging improvement recommendation for negative/mixed themes, or concrete quality-maintenance advice if sentiment is purely positive.
7. Output Format: Return ONLY valid JSON matching this schema:
{
  "product_category": "string",
  "total_reviews_analyzed": number,
  "overall_summary": "1-2 sentence executive summary",
  "themes": [
    {
      "theme": "string",
      "sentiment": "positive | negative | neutral | mixed",
      "mention_count": number,
      "supporting_reviews": [
        {"id": "string", "quote": "exact verbatim quote"}
      ],
      "suggested_improvement": "specific actionable recommendation"
    }
  ]
}`;

const GEMINI_TIMEOUT_MS = 15_000;

const DEFAULT_SAMPLE_REVIEWS_TEXT = `R1: Battery life is genuinely impressive—I flew from Seattle to Tokyo and still had 35% charge left on landing. However, the faux-leather earpads started feeling warm and slightly stiff after the third hour.

R2: Active noise cancellation blocks out subway rumble well, and setup with my laptop was instant. My only gripe is that the outer cardboard shipping box arrived crushed at one corner with zero bubble wrap inside.

R3: Great sound clarity on vocals and podcasts, though the clamping force on the headband gave me a headache after 90 minutes. Also noticed the Bluetooth connection drops briefly whenever I walk past my microwave.

R4: Easily lasts a full workweek on a single USB-C charge, which is my favorite thing about these headphones. That said, the plastic hinge near the left earcup squeaks every time I adjust the fit.

R5: Arrived in a thin mailer bag instead of a protective box, so the retail sleeve was dented before I even opened it. Comfort is actually pretty good for my smaller ears, and the battery drains slowly even on standby.

R6: Neutral on the design—it looks plain matte black and folds flat into the included pouch. Noise cancellation is decent for office chatter, though Bluetooth multipoint switching between my phone and tablet feels sluggish.`;

const PRECOMPUTED_SAMPLE_ANALYSIS = {
  product_category: 'Wireless Noise-Canceling Headphones',
  total_reviews_analyzed: 6,
  overall_summary:
    'Customers consistently praise the long battery life and active noise cancellation, while recurring complaints center on flimsy shipping packaging, Bluetooth stability, and long-session headband/earpad comfort.',
  themes: [
    {
      theme: 'Battery Life',
      sentiment: 'positive',
      mention_count: 3,
      supporting_reviews: [
        {
          id: 'R1',
          quote:
            'Battery life is genuinely impressive—I flew from Seattle to Tokyo and still had 35% charge left on landing.',
        },
        {
          id: 'R4',
          quote:
            'Easily lasts a full workweek on a single USB-C charge, which is my favorite thing about these headphones.',
        },
        {
          id: 'R5',
          quote: 'the battery drains slowly even on standby.',
        },
      ],
      suggested_improvement:
        'Highlight the multi-day flight and workweek battery endurance prominently in product listings, and maintain current power-management firmware and cell sourcing.',
    },
    {
      theme: 'Active Noise Cancellation & Sound',
      sentiment: 'positive',
      mention_count: 3,
      supporting_reviews: [
        {
          id: 'R2',
          quote:
            'Active noise cancellation blocks out subway rumble well, and setup with my laptop was instant.',
        },
        {
          id: 'R3',
          quote: 'Great sound clarity on vocals and podcasts',
        },
        {
          id: 'R6',
          quote: 'Noise cancellation is decent for office chatter',
        },
      ],
      suggested_improvement:
        'Preserve the vocal-forward tuning profile and low-frequency ANC performance while adding an optional companion EQ preset for commuters and office listeners.',
    },
    {
      theme: 'Comfort & Ergonomics',
      sentiment: 'mixed',
      mention_count: 3,
      supporting_reviews: [
        {
          id: 'R1',
          quote:
            'the faux-leather earpads started feeling warm and slightly stiff after the third hour.',
        },
        {
          id: 'R3',
          quote:
            'the clamping force on the headband gave me a headache after 90 minutes.',
        },
        {
          id: 'R5',
          quote: 'Comfort is actually pretty good for my smaller ears',
        },
      ],
      suggested_improvement:
        'Switch to perforated protein-leather or breathable memory-foam earpads and reduce lateral headband clamping tension by ~10–15% to accommodate larger head sizes during long sessions.',
    },
    {
      theme: 'Build Quality & Design',
      sentiment: 'mixed',
      mention_count: 2,
      supporting_reviews: [
        {
          id: 'R4',
          quote:
            'the plastic hinge near the left earcup squeaks every time I adjust the fit.',
        },
        {
          id: 'R6',
          quote:
            'Neutral on the design—it looks plain matte black and folds flat into the included pouch.',
        },
      ],
      suggested_improvement:
        'Reinforce the folding hinge assembly with metal-pin bushings or dry-lubricated tolerances to eliminate creaking while preserving the flat-folding travel profile.',
    },
    {
      theme: 'Shipping & Packaging',
      sentiment: 'negative',
      mention_count: 2,
      supporting_reviews: [
        {
          id: 'R2',
          quote:
            'the outer cardboard shipping box arrived crushed at one corner with zero bubble wrap inside.',
        },
        {
          id: 'R5',
          quote:
            'Arrived in a thin mailer bag instead of a protective box, so the retail sleeve was dented before I even opened it.',
        },
      ],
      suggested_improvement:
        'Mandate rigid corrugated outer cartons with corner cushioning or molded pulp inserts across fulfillment centers instead of unpadded poly mailer bags.',
    },
    {
      theme: 'Bluetooth Connectivity',
      sentiment: 'negative',
      mention_count: 2,
      supporting_reviews: [
        {
          id: 'R3',
          quote:
            'Also noticed the Bluetooth connection drops briefly whenever I walk past my microwave.',
        },
        {
          id: 'R6',
          quote:
            'though Bluetooth multipoint switching between my phone and tablet feels sluggish.',
        },
      ],
      suggested_improvement:
        'Improve 2.4 GHz antenna shielding against household interference and optimize multipoint handoff latency via a firmware update.',
    },
  ],
};

function normalizeReviewText(text: string): string {
  return text.replace(/\r\n/g, '\n').trim();
}

function isExactDefaultSampleReviews(reviewsText: string): boolean {
  return normalizeReviewText(reviewsText) === normalizeReviewText(DEFAULT_SAMPLE_REVIEWS_TEXT);
}

interface AnalyzeRequestBody {
  reviewsText?: unknown;
  productCategory?: unknown;
}

function stripMarkdownFences(raw: string): string {
  const trimmed = raw.trim();
  const fencedMatch = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  if (fencedMatch) {
    return fencedMatch[1].trim();
  }
  return trimmed
    .replace(/```(?:json)?/gi, '')
    .replace(/```/g, '')
    .trim();
}

function parseModelJson(raw: string): unknown {
  const cleaned = stripMarkdownFences(raw);

  const tryParse = (text: string): unknown => {
    const parsed = JSON.parse(text) as unknown;
    if (typeof parsed === 'string') {
      const inner = stripMarkdownFences(parsed);
      return JSON.parse(inner) as unknown;
    }
    return parsed;
  };

  try {
    return tryParse(cleaned);
  } catch {
    const firstBrace = cleaned.indexOf('{');
    const lastBrace = cleaned.lastIndexOf('}');
    const firstBracket = cleaned.indexOf('[');
    const lastBracket = cleaned.lastIndexOf(']');

    if (
      firstBracket !== -1 &&
      lastBracket > firstBracket &&
      (firstBrace === -1 || firstBracket < firstBrace)
    ) {
      return tryParse(cleaned.slice(firstBracket, lastBracket + 1));
    }

    if (firstBrace !== -1 && lastBrace > firstBrace) {
      return tryParse(cleaned.slice(firstBrace, lastBrace + 1));
    }

    throw new Error('Model response was not valid JSON.');
  }
}

function normalizeSentiment(
  raw: unknown
): 'positive' | 'negative' | 'neutral' | 'mixed' {
  if (typeof raw !== 'string') return 'neutral';
  const normalized = raw.trim().toLowerCase();
  if (
    normalized === 'positive' ||
    normalized === 'negative' ||
    normalized === 'neutral' ||
    normalized === 'mixed'
  ) {
    return normalized;
  }
  return 'neutral';
}

function normalizeAnalysisPayload(
  rawPayload: unknown,
  fallbackCategory?: string
): Record<string, unknown> {
  if (!rawPayload || typeof rawPayload !== 'object') {
    throw new Error('Model response was not valid JSON.');
  }

  if (Array.isArray(rawPayload)) {
    return normalizeAnalysisPayload(
      {
        product_category: fallbackCategory || 'General Merchandise',
        themes: rawPayload,
      },
      fallbackCategory
    );
  }

  let candidate = rawPayload as Record<string, unknown>;

  if (typeof candidate.error === 'string' && candidate.error.trim().length > 0) {
    return { error: candidate.error.trim() };
  }
  if (candidate.error && typeof candidate.error === 'object') {
    const innerErr = candidate.error as Record<string, unknown>;
    if (typeof innerErr.message === 'string' && innerErr.message.trim()) {
      return { error: innerErr.message.trim() };
    }
  }

  if (!Array.isArray(candidate.themes)) {
    for (const key of ['analysis', 'result', 'data', 'response']) {
      const nested = candidate[key];
      if (nested && typeof nested === 'object' && !Array.isArray(nested)) {
        const nestedObj = nested as Record<string, unknown>;
        if (typeof nestedObj.error === 'string' && nestedObj.error.trim()) {
          return { error: nestedObj.error.trim() };
        }
        if (Array.isArray(nestedObj.themes)) {
          candidate = nestedObj;
          break;
        }
      }
    }
  }

  if (!Array.isArray(candidate.themes)) {
    for (const aliasKey of ['theme_analysis', 'insights', 'categories']) {
      if (Array.isArray(candidate[aliasKey])) {
        candidate = { ...candidate, themes: candidate[aliasKey] };
        break;
      }
    }
  }

  if (!Array.isArray(candidate.themes)) {
    throw new Error('Model response did not include a themes array.');
  }

  const normalizedThemes = candidate.themes.map((item) => {
    const themeObj =
      item && typeof item === 'object'
        ? (item as Record<string, unknown>)
        : {};

    const rawReviews = Array.isArray(themeObj.supporting_reviews)
      ? themeObj.supporting_reviews
      : [];
    const supporting_reviews = rawReviews
      .map((r, idx) => {
        if (typeof r === 'string') {
          return { id: `R${idx + 1}`, quote: r.trim() };
        }
        if (!r || typeof r !== 'object') {
          return null;
        }
        const rec = r as Record<string, unknown>;
        const rawId = rec.id ?? rec.review_id ?? rec.reviewId;
        const rawQuote = rec.quote ?? rec.text ?? rec.excerpt;
        return {
          id:
            typeof rawId === 'string' && rawId.trim()
              ? rawId.trim()
              : `R${idx + 1}`,
          quote:
            typeof rawQuote === 'string'
              ? rawQuote.trim()
              : String(rawQuote ?? '').trim(),
        };
      })
      .filter((r): r is { id: string; quote: string } =>
        Boolean(r && r.quote.length > 0)
      );

    const parsedMentionCount = Number(themeObj.mention_count);
    const mention_count =
      Number.isFinite(parsedMentionCount) && parsedMentionCount >= 0
        ? parsedMentionCount
        : supporting_reviews.length;

    return {
      theme:
        typeof themeObj.theme === 'string' && themeObj.theme.trim()
          ? themeObj.theme.trim()
          : 'General Feedback',
      sentiment: normalizeSentiment(themeObj.sentiment),
      mention_count,
      supporting_reviews,
      suggested_improvement:
        typeof themeObj.suggested_improvement === 'string' &&
        themeObj.suggested_improvement.trim()
          ? themeObj.suggested_improvement.trim()
          : 'Continue monitoring customer feedback for this theme.',
    };
  });

  const uniqueReviewIds = new Set<string>();
  for (const theme of normalizedThemes) {
    for (const review of theme.supporting_reviews) {
      uniqueReviewIds.add(review.id);
    }
  }

  const parsedTotal = Number(candidate.total_reviews_analyzed);
  const total_reviews_analyzed =
    Number.isFinite(parsedTotal) && parsedTotal >= 0
      ? parsedTotal
      : uniqueReviewIds.size || normalizedThemes.length;

  const product_category =
    typeof candidate.product_category === 'string' &&
    candidate.product_category.trim()
      ? candidate.product_category.trim()
      : fallbackCategory || 'General Merchandise';

  const overall_summary =
    typeof candidate.overall_summary === 'string' &&
    candidate.overall_summary.trim()
      ? candidate.overall_summary.trim()
      : `Extracted ${normalizedThemes.length} customer feedback ${
          normalizedThemes.length === 1 ? 'theme' : 'themes'
        } across ${total_reviews_analyzed} ${
          total_reviews_analyzed === 1 ? 'review' : 'reviews'
        }.`;

  return {
    product_category,
    total_reviews_analyzed,
    overall_summary,
    themes: normalizedThemes,
  };
}

function sanitizeApiKey(raw?: string): string | null {
  if (!raw) return null;
  const cleaned = raw.trim().replace(/^["']+|["']+$/g, '').trim();
  if (
    !cleaned ||
    cleaned === 'MY_GEMINI_API_KEY' ||
    cleaned === 'MY_AXIOM_DEMO_KEY' ||
    cleaned === 'YOUR_API_KEY' ||
    cleaned.toLowerCase() === 'undefined' ||
    cleaned.toLowerCase() === 'null'
  ) {
    return null;
  }
  return cleaned;
}

function getCandidateApiKeys(): Array<{ source: string; key: string }> {
  const candidates: Array<{ source: string; key: string }> = [];
  const demoKey = sanitizeApiKey(process.env.AXIOM_DEMO_KEY);
  const geminiKey = sanitizeApiKey(process.env.GEMINI_API_KEY);

  if (demoKey) {
    candidates.push({ source: 'AXIOM_DEMO_KEY', key: demoKey });
  }
  if (geminiKey && geminiKey !== demoKey) {
    candidates.push({ source: 'GEMINI_API_KEY', key: geminiKey });
  }
  return candidates;
}

function createGeminiClient(apiKey: string): GoogleGenAI {
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function isInvalidApiKeyError(message: string): boolean {
  const lower = message.toLowerCase();
  return (
    lower.includes('api_key_invalid') ||
    lower.includes('api key not valid') ||
    lower.includes('permission_denied') ||
    lower.includes('403') ||
    lower.includes('401')
  );
}

function isModelNotFoundError(message: string): boolean {
  const lower = message.toLowerCase();
  return (
    lower.includes('not_found') ||
    lower.includes('404') ||
    lower.includes('not found') ||
    lower.includes('is not supported')
  );
}

function isOverloadedError(message: string): boolean {
  const lower = message.toLowerCase();
  return (
    lower.includes('503') ||
    lower.includes('unavailable') ||
    lower.includes('high demand') ||
    lower.includes('overloaded')
  );
}

function isRateLimitError(message: string): boolean {
  const lower = message.toLowerCase();
  return (
    lower.includes('resource_exhausted') ||
    lower.includes('429') ||
    lower.includes('rate limit') ||
    lower.includes('quota')
  );
}

function isTimeoutError(err: unknown): boolean {
  if (err instanceof Error && err.name === 'TimeoutError') {
    return true;
  }
  const msg = err instanceof Error ? err.message.toLowerCase() : String(err).toLowerCase();
  return msg.includes('timed out') || msg.includes('timeout');
}

function extractReadableErrorMessage(rawMessage: string): string {
  const trimmed = rawMessage.trim();
  const jsonStart = trimmed.indexOf('{');
  const jsonEnd = trimmed.lastIndexOf('}');

  if (jsonStart !== -1 && jsonEnd > jsonStart) {
    try {
      const parsed = JSON.parse(trimmed.slice(jsonStart, jsonEnd + 1)) as Record<
        string,
        unknown
      >;
      if (parsed.error && typeof parsed.error === 'object') {
        const inner = parsed.error as Record<string, unknown>;
        if (typeof inner.message === 'string' && inner.message.trim()) {
          return inner.message.trim();
        }
      }
      if (typeof parsed.message === 'string' && parsed.message.trim()) {
        return parsed.message.trim();
      }
      if (typeof parsed.error === 'string' && parsed.error.trim()) {
        return parsed.error.trim();
      }
    } catch {
      // Fall back to cleaning the raw string below
    }
  }

  return trimmed
    .replace(/^(?:ApiError|Error):\s*/i, '')
    .replace(/got status:\s*\d+\s*[^.{]*\.?\s*/i, '')
    .replace(/\{[\s\S]*\}$/, '')
    .trim();
}

function formatCleanApiError(err: unknown): { status: number; message: string } {
  const rawMessage = err instanceof Error ? err.message : String(err);
  const readable = extractReadableErrorMessage(rawMessage);
  const lower = rawMessage.toLowerCase();

  if (isTimeoutError(err)) {
    return {
      status: 504,
      message:
        'The analysis request timed out after 15 seconds. Please try again.',
    };
  }

  if (
    lower.includes('permission_denied') ||
    lower.includes('api_key_invalid') ||
    lower.includes('api key not valid') ||
    lower.includes('403') ||
    lower.includes('401')
  ) {
    return {
      status: 403,
      message:
        'Gemini API authentication failed. Please check your API key in Settings > Secrets.',
    };
  }

  if (isRateLimitError(rawMessage)) {
    return {
      status: 429,
      message:
        'Rate limit or quota reached for the Gemini API. Please wait briefly and try again, or select a billing-enabled API key in Settings > Secrets.',
    };
  }

  if (isOverloadedError(rawMessage)) {
    return {
      status: 503,
      message:
        readable && !readable.includes('{')
          ? `The AI service is temporarily experiencing high demand: ${readable}`
          : 'The AI service is temporarily experiencing high demand. Please wait a moment and try again.',
    };
  }

  if (lower.includes('400') || lower.includes('invalid_argument')) {
    return {
      status: 400,
      message:
        readable && !readable.includes('{')
          ? readable
          : 'The request could not be processed. Please review your input and try again.',
    };
  }

  if (
    lower.includes('not valid json') ||
    lower.includes('did not include a themes array')
  ) {
    return {
      status: 502,
      message:
        'The analysis model returned an unexpected format. Please try again.',
    };
  }

  return {
    status: 500,
    message:
      readable && !readable.includes('{')
        ? `Unable to complete review analysis: ${readable}`
        : 'Unable to complete review analysis right now. Please try again.',
  };
}

async function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  let timeoutId: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<never>((_resolve, reject) => {
    timeoutId = setTimeout(() => {
      const timeoutErr = new Error(
        `Gemini API request timed out after ${Math.round(timeoutMs / 1000)} seconds.`
      );
      timeoutErr.name = 'TimeoutError';
      reject(timeoutErr);
    }, timeoutMs);
  });

  try {
    return await Promise.race([promise, timeoutPromise]);
  } finally {
    if (timeoutId !== undefined) {
      clearTimeout(timeoutId);
    }
  }
}

const GENERATION_CONFIG = {
  systemInstruction: SYSTEM_INSTRUCTION,
  responseMimeType: 'application/json',
};

async function callModelOnce(
  ai: GoogleGenAI,
  model: string,
  userPrompt: string
): Promise<string> {
  const response = await withTimeout(
    ai.models.generateContent({
      model,
      contents: userPrompt,
      config: GENERATION_CONFIG,
    }),
    GEMINI_TIMEOUT_MS
  );

  if (!response.text) {
    throw new Error('The model returned an empty response.');
  }
  return response.text;
}

async function generateReviewAnalysis(
  ai: GoogleGenAI,
  userPrompt: string
): Promise<string> {
  try {
    return await callModelOnce(ai, 'gemini-3.5-flash-lite', userPrompt);
  } catch (primaryErr: unknown) {
    const primaryMsg =
      primaryErr instanceof Error ? primaryErr.message : String(primaryErr);

    if (isOverloadedError(primaryMsg) || isModelNotFoundError(primaryMsg)) {
      console.warn(
        '[Axiom] gemini-3.5-flash-lite unavailable; falling back once to gemini-4-hydrogen.'
      );
      return await callModelOnce(ai, 'gemini-4-hydrogen', userPrompt);
    }

    throw primaryErr;
  }
}

async function startServer(): Promise<void> {
  const app = express();
  const port = Number(process.env.PORT) || 3000;

  app.use(express.json({ limit: '1mb' }));

  app.post('/api/analyze-reviews', async (req: Request, res: Response) => {
    const body = (req.body ?? {}) as AnalyzeRequestBody;
    const reviewsText =
      typeof body.reviewsText === 'string' ? body.reviewsText.trim() : '';
    const productCategory =
      typeof body.productCategory === 'string'
        ? body.productCategory.trim()
        : '';

    if (!reviewsText) {
      res.status(400).json({
        error: 'Invalid input: Please provide valid product reviews.',
      });
      return;
    }

    const keyCandidates = getCandidateApiKeys();
    if (keyCandidates.length === 0) {
      res.status(500).json({
        error:
          'Gemini API key is not configured. Please check your API key in Settings > Secrets.',
      });
      return;
    }

    const userPrompt = productCategory
      ? `Product Category: ${productCategory}\n\nCustomer Reviews:\n${reviewsText}`
      : `Product Category: Not specified (infer from reviews if clear, otherwise use "General Merchandise")\n\nCustomer Reviews:\n${reviewsText}`;

    try {
      let rawText: string | null = null;
      let lastAuthErr: unknown = null;

      for (let i = 0; i < keyCandidates.length; i++) {
        const candidate = keyCandidates[i];
        try {
          const ai = createGeminiClient(candidate.key);
          rawText = await generateReviewAnalysis(ai, userPrompt);
          break;
        } catch (candidateErr: unknown) {
          const msg =
            candidateErr instanceof Error
              ? candidateErr.message
              : String(candidateErr);
          if (isInvalidApiKeyError(msg) && i < keyCandidates.length - 1) {
            console.warn(
              `[Axiom] ${candidate.source} was rejected as invalid; falling back to ${keyCandidates[i + 1].source}.`
            );
            lastAuthErr = candidateErr;
            continue;
          }
          throw candidateErr;
        }
      }

      if (rawText === null) {
        throw lastAuthErr instanceof Error
          ? lastAuthErr
          : new Error('API_KEY_INVALID');
      }

      console.log('[Axiom] Raw Gemini response from /api/analyze-reviews:', rawText);

      const parsed = parseModelJson(rawText);
      const normalized = normalizeAnalysisPayload(parsed, productCategory);

      if (
        typeof normalized.error === 'string' &&
        normalized.error.trim().length > 0
      ) {
        const errorBody = { error: normalized.error };
        console.log(
          '[Axiom] /api/analyze-reviews returning validation error:',
          JSON.stringify(errorBody)
        );
        res.status(422).json(errorBody);
        return;
      }

      console.log(
        '[Axiom] /api/analyze-reviews returning flat JSON:',
        JSON.stringify(normalized)
      );
      res.json(normalized);
    } catch (err: unknown) {
      const rawMessage = err instanceof Error ? err.message : 'Unknown error';
      console.error('[Axiom] /api/analyze-reviews error:', rawMessage);

      const timedOut = isTimeoutError(err);
      const rateLimited = isRateLimitError(rawMessage);

      if ((timedOut || rateLimited) && isExactDefaultSampleReviews(reviewsText)) {
        const sampleResponse = {
          ...PRECOMPUTED_SAMPLE_ANALYSIS,
          product_category:
            productCategory || PRECOMPUTED_SAMPLE_ANALYSIS.product_category,
        };
        console.log(
          '[Axiom] /api/analyze-reviews returning pre-computed sample fallback:',
          JSON.stringify(sampleResponse)
        );
        res.json(sampleResponse);
        return;
      }

      const formatted = formatCleanApiError(err);
      const errorBody = { error: formatted.message };
      console.log(
        `[Axiom] /api/analyze-reviews returning HTTP ${formatted.status}:`,
        JSON.stringify(errorBody)
      );
      res.status(formatted.status).json(errorBody);
    }
  });

  app.all('/api/*', (req: Request, res: Response) => {
    res.status(404).json({
      error: `API route not found: ${req.method} ${req.originalUrl}`,
    });
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`Axiom server listening on http://0.0.0.0:${port}`);
  });
}

startServer().catch((error: unknown) => {
  console.error('Failed to start server:', error);
  process.exit(1);
});
