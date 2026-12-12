# TaskLite

TaskLite is a tiny command-line task manager used as the sample corpus for the
sLLM RAG pipeline. It stores tasks in a JSON file, supports due dates, and has
no third-party dependencies.

## Usage

```bash
python -m tasklite.cli add "Write the report" --due 2026-01-15
python -m tasklite.cli list
python -m tasklite.cli complete 1
python -m tasklite.cli delete 1
```

Tasks are persisted to `tasks.json` in the current directory unless `--store`
points at another file.
