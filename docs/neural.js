// DistilBERT and Qwen in the browser. Each loader downloads its model once (the browser caches it)
// and returns text -> [label, confidence].
import {
  AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer,
  LogitsProcessor, LogitsProcessorList, env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
import { best } from "./predict.js";

env.allowLocalModels = true;
env.localModelPath = "models/";
env.backends.onnx.wasm.proxy = true; // run in a worker so the page does not freeze

export async function loadDistilbert(_, progress_callback) {
  const tokenizer = await AutoTokenizer.from_pretrained("distilbert");
  const model = await AutoModelForSequenceClassification.from_pretrained("distilbert", {
    dtype: "q8", device: "wasm", use_external_data_format: 2, progress_callback, // 2 data files, see export_web.py
  });
  return async (text) => {
    const { logits } = await model(await tokenizer(text, { truncation: true, max_length: 128 }));
    return best(Object.values(model.config.id2label), logits.data);
  };
}

// The same prompt and answer-token comparison as classifiers/qwen.py.
export async function loadQwen({ categories, qwen }, progress_callback) {
  const name = "onnx-community/Qwen2.5-0.5B-Instruct";
  const tokenizer = await AutoTokenizer.from_pretrained(name);
  const model = await AutoModelForCausalLM.from_pretrained(name, { dtype: "q8", device: "wasm", progress_callback });

  const labels = Object.keys(categories);
  const menu = qwen.answers.map((answer, i) => `${answer}: ${categories[labels[i]]}`).join("\n");
  const prompt = [{ role: "system", content: `${qwen.system}\nCategories:\n${menu}` }];
  qwen.shots.forEach((shot, i) =>
    prompt.push({ role: "user", content: shot }, { role: "assistant", content: qwen.answers[i] }));
  const ids = qwen.answers.map((answer) => tokenizer.encode(answer, { add_special_tokens: false })[0]);

  return async (text) => {
    const chat = [...prompt, { role: "user", content: text.slice(0, 1500) }];
    const inputs = tokenizer.apply_chat_template(chat, { add_generation_prompt: true, return_dict: true });
    let scores;
    // generate() is only used to reach the scores of the next token; its output is ignored.
    class Grab extends LogitsProcessor {
      _call(_, logits) {
        scores = ids.map((id) => logits[0].data[id]);
        return logits;
      }
    }
    const logits_processor = new LogitsProcessorList();
    logits_processor.push(new Grab());
    await model.generate({ ...inputs, max_new_tokens: 1, do_sample: false, logits_processor });
    return best(labels, scores);
  };
}
