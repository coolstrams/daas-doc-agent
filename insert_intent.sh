python scripts/manage_intents.py add \
    --question "帮我定个会议室" \
    --intent action \
    --tool book_meeting_room \
    --params '{"room":"3号会议室", "date":"2026-06-05", "start_time":"14:00", "end_time":"15:30", "topic":"研发讨论会"}'