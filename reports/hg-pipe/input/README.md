# Исходная реализация

Авторский квантованный HLS/RTL-тракт DeiT‑Tiny включает PATCH_EMBED, 12 пар ATTN/MLP и HEAD. Ядро BlockSequence собиралось для xcu250-figd2104-2-e при 10 нс. PATCH_EMBED использует COP=32 и загрузку весов из ROM в URAM перед вычислением. [Проверка выбранного COP и хеши исходников](patch-embed-verification.json).
