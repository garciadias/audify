# Using Commercial APIs with Audify

Audify can use commercial LLM APIs instead of a local Ollama model to write scripts and translate, through [LiteLLM](https://docs.litellm.ai/docs/providers): DeepSeek, Anthropic Claude, OpenAI GPT, Google Gemini and any other provider LiteLLM supports.

## Supported APIs

- **DeepSeek** (`DEEPSEEK` key)
- **Anthropic Claude** (`ANTHROPIC` key)
- **OpenAI GPT** (`OPENAI` key)
- **Google Gemini** (`GEMINI` or `GOOGLE` key)

## Setup

### 1. Create a `.keys` File

Create a `.keys` file in the project root directory with your API keys:

```bash
cp .keys.example .keys
```

Edit the `.keys` file and add your API keys:

```
DEEPSEEK=sk-your-deepseek-api-key-here
ANTHROPIC=sk-ant-your-anthropic-api-key-here
OPENAI=sk-your-openai-api-key-here
GEMINI=your-google-api-key-here
# Or use GOOGLE (both names are equivalent):
# GOOGLE=your-google-api-key-here
```

**Note:** For Google Gemini, you can use either `GEMINI` or `GOOGLE` as the key name in your `.keys` file. Both are supported and equivalent, and a name is read case insensitively (`gemini=` is the same setting as `GEMINI=`). Audify exports either name to `GEMINI_API_KEY`, the one variable it writes for Gemini; an exported `GOOGLE_API_KEY` of your own is read by the client too, and is left as it is.

**Important Security Notes:**

- The `.keys` file is already in `.gitignore` to prevent accidental commits
- Never commit API keys to version control
- Keep your API keys secure and private
- You can also set API keys as environment variables (e.g., `DEEPSEEK_API_KEY`)

### 2. Get API Keys

#### DeepSeek

1. Visit [https://platform.deepseek.com/](https://platform.deepseek.com/)
2. Sign up for an account
3. Generate an API key from your dashboard

#### Anthropic Claude

1. Visit [https://console.anthropic.com/](https://console.anthropic.com/)
2. Create an account
3. Generate an API key

#### OpenAI

1. Visit [https://platform.openai.com/](https://platform.openai.com/)
2. Sign up and add billing information
3. Generate an API key from the API section

#### Google Gemini

1. Visit [https://ai.google.dev/](https://ai.google.dev/)
2. Get started with Gemini API
3. Create an API key

## Usage

To use a commercial API, prefix the model name with `api:` when using the `-m` or `--llm-model` option:

### DeepSeek Examples

```bash
# Using DeepSeek Chat
audify mybook.epub -m "api:deepseek/deepseek-chat"

# Using DeepSeek R1 (reasoning model)
audify mybook.epub -m "api:deepseek/deepseek-reasoner"
```

### Other Providers

The text after `api:` is a LiteLLM model name, `<provider>/<model>`. Use a
model your provider serves today; providers retire model names often, so this
page names none:

```bash
audify mybook.epub -m "api:anthropic/<model>"
audify mybook.epub -m "api:openai/<model>"
audify mybook.epub -m "api:gemini/<model>"
```

## Complete Example

```bash
# Create audiobook using DeepSeek with Spanish translation
# (the scripts are kept in the book's scripts/ folder)
audify mybook.epub \
  -m "api:deepseek/deepseek-chat" \
  -l en \
  -t es \
  -v af_bella

# Create audiobook from PDF using a Claude model
audify document.pdf \
  -m "api:anthropic/<model>" \
  -l en \
  -v af_sarah

# Process directory of books using a GPT model
audify ./books/ \
  -m "api:openai/<model>" \
  -l en \
  -o ./output
```

## Comparing Ollama vs Commercial APIs

| Feature | Ollama (Local) | Commercial APIs |
|---------|---------------|-----------------|
| **Cost** | Free | Pay per token |
| **Privacy** | Complete privacy | Data sent to cloud |
| **Speed** | Depends on hardware | Depends on the provider |
| **Quality** | Varies by model | Varies by model |
| **Internet** | Not required | Required |
| **Setup** | Install Ollama + models | Just API key |

## Troubleshooting

### API Key Not Found

```
Error: API key issue. Please ensure your API key is properly configured
```

**Solution:** Check that:

1. The `.keys` file exists in the project root
2. The API key is properly formatted (e.g., `DEEPSEEK=sk-...`)
3. No extra spaces around the `=` sign
4. The key name matches the service (DEEPSEEK, ANTHROPIC, OPENAI, GEMINI)

### Connection Error

```
Error: Could not connect to commercial API
```

**Solution:**

1. Check your internet connection
2. Verify the API key is valid
3. Check if the API service is experiencing downtime
4. Ensure you have API credits/billing enabled

### Invalid Model Name

```
Error: Failed to generate script due to: ...
```

**Solution:**

1. Verify the model name is correct (check API documentation)
2. Ensure you're using the `api:` prefix
3. Some models may require specific API access tiers

## Environment Variables (Alternative to .keys file)

Instead of using a `.keys` file, you can set environment variables:

```bash
# Bash/Zsh
export DEEPSEEK_API_KEY="sk-your-key"
export ANTHROPIC_API_KEY="sk-ant-your-key"
export OPENAI_API_KEY="sk-your-key"
# For Google Gemini, use either GOOGLE_API_KEY or GEMINI_API_KEY (both work):
export GOOGLE_API_KEY="your-key"
# export GEMINI_API_KEY="your-key"  # Alternative, equivalent to above

# Then run normally
audify mybook.epub -m "api:deepseek/deepseek-chat"
```

## Cost Considerations

Commercial APIs charge based on token usage (input + output). Audiobook generation can use significant tokens due to:

- Processing entire chapters
- Generating narrative scripts
- Multiple chapters per book

**Tips to minimize costs:**

1. Use a lower-priced model for drafts
2. Limit `--max-chapters` for testing
3. Monitor your API usage on the provider's dashboard
4. Consider using Ollama for testing, then commercial APIs for final output

## Technical Details

The implementation uses [LiteLLM](https://github.com/BerriAI/litellm) to provide a unified interface across different API providers. This means:

- Consistent API regardless of provider
- Easy to add new providers
- Automatic retry and error handling
- Unified token counting

Model names are passed directly to LiteLLM, so any model supported by LiteLLM can be used with the `api:` prefix.
