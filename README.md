# Evaluation-Dashboard-RAG

*Work in progress: scoring, gate and dashboard work; the check of the LLM judge is not done yet.*

Teams change a prompt, a model or a chunk size in their RAG system and guess whether it helped. This tool scores a
run on a fixed question set, keeps it together with its settings, shows it next to earlier runs, and fails the build
when a change makes the answers worse.
