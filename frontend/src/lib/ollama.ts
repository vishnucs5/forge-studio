import { CopilotResponse, CopilotSuggestion } from '../types';

export interface OllamaStatus {
  online: boolean;
  model: string;
  url: string;
}

export interface CopilotContext {
  current_prompt?: string;
  current_negative?: string;
  current_steps?: number;
  current_cfg?: number;
  current_sampler?: string;
  width?: number;
  height?: number;
  seed?: number | null;
  denoise?: number;
  model?: string;
  active_loras?: string[];
}

export class OllamaAdapter {
  private baseUrl: string;

  constructor(baseUrl: string = '/api') {
    this.baseUrl = baseUrl.replace(/\/$/, '');
  }

  /**
   * Check Ollama connectivity and model status through backend.
   */
  async checkStatus(): Promise<OllamaStatus> {
    try {
      const res = await fetch(`${this.baseUrl}/status`);
      if (res.ok) {
        const data = await res.json();
        return {
          online: Boolean(data.ollama_online),
          model: data.ollama_model || 'qwen3-coder:30b',
          url: data.ollama_url || 'http://127.0.0.1:11434',
        };
      }
      return { online: false, model: 'qwen3-coder:30b', url: 'http://127.0.0.1:11434' };
    } catch {
      return { online: false, model: 'qwen3-coder:30b', url: 'http://127.0.0.1:11434' };
    }
  }

  /**
   * Send copilot task query to backend Ollama bridge.
   * Responses are strictly review-only and never mutate client state directly.
   */
  async sendMessage(
    task: 'improve_prompt' | 'variations' | 'configure_generation' | 'explain',
    message: string,
    context: CopilotContext = {}
  ): Promise<CopilotResponse> {
    const res = await fetch(`${this.baseUrl}/copilot/prompt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        task,
        message,
        current_context: context,
      }),
    });

    if (!res.ok) {
      const errorText = await res.text();
      throw new Error(`Copilot request failed: ${errorText}`);
    }

    return await res.json();
  }

  /**
   * Expand / improve prompt with photographic, cinematic, and optic tags.
   */
  async improvePrompt(prompt: string, context?: CopilotContext): Promise<CopilotResponse> {
    return this.sendMessage('improve_prompt', prompt, context);
  }

  /**
   * Generate 3-4 distinct stylistic prompt variations.
   */
  async generateVariations(prompt: string, context?: CopilotContext): Promise<CopilotResponse> {
    return this.sendMessage('variations', prompt, context);
  }

  /**
   * Suggest optimal technical parameters (steps, CFG, sampler, dimensions) for workstation.
   */
  async suggestParameters(prompt: string, context?: CopilotContext): Promise<CopilotResponse> {
    return this.sendMessage('configure_generation', prompt, context);
  }
}

export const ollama = new OllamaAdapter();
