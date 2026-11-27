; ============================================================================
; tokenizer.asm — Pure x86-64 SentencePiece Unigram Viterbi DP Encoder,
;                 UTF-8 Decoder & Sarashina2.2 Chat Template
;
; Uses the pre-built FNV-1a + Fibonacci open-addressing piece table directly
; from the mmap'd .asmbin v3 file (zero heap allocations, zero libc).
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define TOK_MAX_NORM_BYTES  16384

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_unigram
global tok_build_chat_prompt
global tok_write_stdout

; ----------------------------------------------------------------------------
; uint64 tok_encode_unigram(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
;
; Exact SentencePiece Unigram Viterbi DP matching Sarashina2.2 tokenizer.model:
;   1. Escape ASCII space ' ' (0x20) -> U+2581 ('▁', E2 96 81)
;   2. Forward Viterbi DP over UTF-8 char boundaries (up to max_piece_chars=8,
;      max_piece_bytes=24) with incremental 64-bit FNV-1a + Fibonacci HT lookup
;   3. Single-char <unk> fallback (score = min_score - 10.0) when no 1-char
;      NORMAL piece matches
;   4. Backtrack from norm_len -> 0, expanding <unk> spans to <0xNN> byte tokens
; ----------------------------------------------------------------------------
tok_encode_unigram:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes(48) + 56 + ret(8) = 112 (16B aligned)
    ; Stack locals:
    ;   [rsp + 0]  = out_toks
    ;   [rsp + 8]  = max_toks
    ;   [rsp + 16] = norm_len
    ;   [rsp + 24] = (unused)
    ;   [rsp + 32] = clen
    ;   [rsp + 40] = end
    ;   [rsp + 48] = has_single (uint32)
    ;   [rsp + 52] = c_idx (uint32)

    mov     [rsp + 0], rdx              ; out_toks
    mov     [rsp + 8], rcx              ; max_toks
    test    rsi, rsi
    jz      .ret_zero
    test    rcx, rcx
    jz      .ret_zero

    ; Step 1: Escape ASCII space ' ' (0x20) -> '▁' (0xE2 0x96 0x81) into tok_norm_buf
    lea     r13, [rel tok_norm_buf]
    xor     r9d, r9d                    ; src idx
    xor     r10d, r10d                  ; dst idx (norm_len)
.norm_lp:
    cmp     r9, rsi
    jae     .norm_done
    movzx   eax, byte [rdi + r9]
    cmp     al, ' '
    je      .esc_sp
    cmp     r10, TOK_MAX_NORM_BYTES
    jae     .norm_done
    mov     [r13 + r10], al
    inc     r10
    inc     r9
    jmp     .norm_lp
.esc_sp:
    lea     rax, [r10 + 3]
    cmp     rax, TOK_MAX_NORM_BYTES
    ja      .norm_done
    mov     byte [r13 + r10], 0xE2
    mov     byte [r13 + r10 + 1], 0x96
    mov     byte [r13 + r10 + 2], 0x81
    add     r10, 3
    inc     r9
    jmp     .norm_lp

.norm_done:
    test    r10, r10
    jz      .ret_zero
    mov     [rsp + 16], r10             ; norm_len

    ; Step 2: Initialize dp_score[0..norm_len] = -1.0e30f, dp_score[0] = 0.0f
    lea     r8, [rel tok_dp_score]
    mov     eax, [rel f_neg_inf]
    xor     ecx, ecx
.init_lp:
    cmp     rcx, r10
    ja      .init_done
    mov     [r8 + rcx*4], eax
    inc     rcx
    jmp     .init_lp
.init_done:
    mov     dword [r8], 0               ; 0.0f
    lea     r8, [rel tok_dp_prev]
    mov     dword [r8], 0
    lea     r8, [rel tok_dp_tok]
    mov     dword [r8], 0

    ; Step 3: Forward Viterbi DP
    lea     r12, [rel g_ctx]
    mov     r14, [r12 + CTX_HT_PTR]
    mov     r15, [r12 + CTX_HT_MASK]
    xor     ebx, ebx                    ; pos = 0

.dp_pos_lp:
    cmp     rbx, [rsp + 16]
    jae     .dp_done

    ; Compute UTF-8 char length clen at norm_buf[pos]
    movzx   eax, byte [r13 + rbx]
    mov     ecx, 1
    cmp     eax, 0x80
    jb      .clen_ok
    mov     ecx, 2
    cmp     eax, 0xE0
    jb      .clen_ok
    mov     ecx, 3
    cmp     eax, 0xF0
    jb      .clen_ok
    mov     ecx, 4
.clen_ok:
    mov     rax, [rsp + 16]
    sub     rax, rbx
    cmp     rcx, rax
    jbe     .clen_clamped
    mov     rcx, rax
.clen_clamped:
    mov     [rsp + 32], rcx             ; clen

    ; Skip unreachable positions
    lea     r8, [rel tok_dp_score]
    vmovss  xmm6, [r8 + rbx*4]
    vucomiss xmm6, [rel f_neg_chk]
    jbe     .dp_next_pos

    mov     dword [rsp + 48], 0         ; has_single = 0
    mov     dword [rsp + 52], 0         ; c_idx = 0
    mov     [rsp + 40], rbx             ; end = pos
    mov     rbp, FNV_OFFSET_BASIS       ; incremental 64-bit FNV-1a hash

.dp_char_lp:
    mov     eax, [rsp + 52]
    cmp     eax, [r12 + CTX_MAX_PIECE_CHARS]
    jae     .dp_chk_unk
    mov     rsi, [rsp + 40]             ; end
    cmp     rsi, [rsp + 16]
    jae     .dp_chk_unk

    ; Compute UTF-8 char length step at norm_buf[end]
    movzx   eax, byte [r13 + rsi]
    mov     ecx, 1
    cmp     eax, 0x80
    jb      .step_ok
    mov     ecx, 2
    cmp     eax, 0xE0
    jb      .step_ok
    mov     ecx, 3
    cmp     eax, 0xF0
    jb      .step_ok
    mov     ecx, 4
.step_ok:
    mov     rax, [rsp + 16]
    sub     rax, rsi
    cmp     rcx, rax
    jbe     .step_clamped
    mov     rcx, rax
.step_clamped:
    ; Enforce max_piece_bytes
    lea     rax, [rsi + rcx]
    sub     rax, rbx
    mov     edx, [r12 + CTX_MAX_PIECE_BYTES]
    cmp     rax, rdx
    ja      .dp_chk_unk

    ; Incremental FNV-1a update over norm_buf[end .. end + step - 1]
    lea     r9, [r13 + rsi]
    mov     r8, FNV_PRIME
    xor     edx, edx
.fnv_lp:
    movzx   eax, byte [r9 + rdx]
    xor     rbp, rax
    imul    rbp, r8
    inc     rdx
    cmp     rdx, rcx
    jb      .fnv_lp

    add     rsi, rcx                    ; end += step
    mov     [rsp + 40], rsi
    mov     r10, rsi
    sub     r10, rbx                    ; sub_len = end - pos

    ; Probe Unigram open-addressing hash table
    mov     rdx, FIB_MULT_64
    imul    rdx, rbp
    mov     ecx, [r12 + CTX_HT_SHIFT]
    shr     rdx, cl                     ; slot = (hash * FIB_MULT_64) >> ht_shift
.probe_lp:
    mov     rax, rdx
    shl     rax, 4                      ; slot * 16 bytes
    mov     edi, [r14 + rax + UHT_TOK_ID]
    cmp     edi, UHT_EMPTY
    je      .dp_next_char               ; empty slot -> piece not in vocabulary
    cmp     [r14 + rax + UHT_HASH], rbp
    jne     .probe_next

    ; Verify exact UTF-8 bytes to guarantee zero false-positive collisions
    mov     r8, [r12 + CTX_NORM_OFFS_PTR]
    mov     r9d, [r8 + rdi*4]           ; p_start
    mov     ecx, [r8 + rdi*4 + 4]       ; p_end
    sub     rcx, r9                     ; p_len
    cmp     rcx, r10
    jne     .probe_next
    mov     r8, [r12 + CTX_NORM_BYTES_PTR]
    add     r8, r9                      ; p_ptr
    lea     r9, [r13 + rbx]             ; sub_ptr = norm_buf + pos
    xor     ecx, ecx
.cmp_lp:
    cmp     rcx, r10
    jae     .probe_hit
    mov     r11b, [r8 + rcx]
    cmp     r11b, [r9 + rcx]
    jne     .probe_next
    inc     rcx
    jmp     .cmp_lp

.probe_next:
    inc     rdx
    and     rdx, r15
    jmp     .probe_lp

.probe_hit:
    cmp     dword [rsp + 52], 0
    jne     .not_single
    mov     dword [rsp + 48], 1         ; has_single = 1
.not_single:
    vaddss  xmm0, xmm6, [r14 + rax + UHT_SCORE]
    lea     r8, [rel tok_dp_score]
    vucomiss xmm0, [r8 + rsi*4]
    jbe     .dp_next_char
    vmovss  [r8 + rsi*4], xmm0
    lea     r8, [rel tok_dp_prev]
    mov     [r8 + rsi*4], ebx
    lea     r8, [rel tok_dp_tok]
    mov     [r8 + rsi*4], edi

.dp_next_char:
    inc     dword [rsp + 52]
    jmp     .dp_char_lp

.dp_chk_unk:
    ; If no single-character NORMAL piece matched at pos, add <unk> edge
    cmp     dword [rsp + 48], 0
    jne     .dp_next_pos
    mov     rsi, rbx
    add     rsi, [rsp + 32]             ; end = pos + clen
    vaddss  xmm0, xmm6, [r12 + CTX_UNK_SCORE]
    lea     r8, [rel tok_dp_score]
    vucomiss xmm0, [r8 + rsi*4]
    jbe     .dp_next_pos
    vmovss  [r8 + rsi*4], xmm0
    lea     r8, [rel tok_dp_prev]
    mov     [r8 + rsi*4], ebx
    lea     r8, [rel tok_dp_tok]
    mov     dword [r8 + rsi*4], SAR_TOK_UNK

.dp_next_pos:
    add     rbx, [rsp + 32]
    jmp     .dp_pos_lp

    ; Step 4: Backtrack from norm_len down to 0, expanding <unk> into byte tokens
.dp_done:
    mov     rcx, [rsp + 16]             ; cur = norm_len
    lea     r8, [rel tok_dp_prev]
    lea     r9, [rel tok_dp_tok]
    lea     r10, [rel tok_bt_buf]
    mov     r11, [r12 + CTX_B2T_PTR]
    xor     edx, edx                    ; cnt = 0
.bt_lp:
    test    rcx, rcx
    jz      .bt_done
    mov     eax, [r8 + rcx*4]           ; prev
    mov     edi, [r9 + rcx*4]           ; tid
    test    edi, edi
    jnz     .bt_normal
    ; <unk> span [prev..cur): push byte_to_tok[norm_buf[i]] in reverse byte order
    mov     rsi, rcx
.bt_byte_lp:
    dec     rsi
    movzx   ebx, byte [r13 + rsi]
    mov     ebx, [r11 + rbx*4]
    cmp     rdx, TOK_MAX_NORM_BYTES
    jae     .bt_byte_next
    mov     [r10 + rdx*4], ebx
    inc     rdx
.bt_byte_next:
    cmp     rsi, rax
    ja      .bt_byte_lp
    mov     rcx, rax
    jmp     .bt_lp
.bt_normal:
    cmp     rdx, TOK_MAX_NORM_BYTES
    jae     .bt_norm_next
    mov     [r10 + rdx*4], edi
    inc     rdx
.bt_norm_next:
    mov     rcx, rax
    jmp     .bt_lp

    ; Step 5: Reverse tok_bt_buf[0..cnt-1] -> out_toks[0..min(cnt, max_toks)-1]
.bt_done:
    test    rdx, rdx
    jz      .ret_zero
    mov     rdi, [rsp + 0]              ; out_toks
    mov     rsi, [rsp + 8]              ; max_toks
    mov     rax, rdx                    ; n_out = min(cnt, max_toks)
    cmp     rax, rsi
    jbe     .rev_cnt_ok
    mov     rax, rsi
.rev_cnt_ok:
    xor     ecx, ecx
    dec     rdx                         ; j = cnt - 1
.rev_lp:
    cmp     rcx, rax
    jae     .exit
    mov     ebx, [r10 + rdx*4]
    mov     [rdi + rcx*4], ebx
    inc     rcx
    dec     rdx
    jmp     .rev_lp

.ret_zero:
    xor     eax, eax
.exit:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; Sarashina2.2 chat template: <|user|>{prompt}</s><|assistant|>
; Returns total number of tokens written to out_toks.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     rbx, r8                     ; think_mode (unused for Sarashina2.2)

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_unigram
    jmp     .done

.chat_mode:
    cmp     r14, 4
    jb      .ret_zero

    ; Prefix: <|user|> (ID 9)
    mov     dword [r13 + 0], SAR_TOK_USER

    ; Encode user message into out_toks + 1
    mov     rdi, r12
    mov     rsi, rax
    lea     rdx, [r13 + 4]
    lea     rcx, [r14 - 3]
    call    tok_encode_unigram
    lea     rcx, [rax + 1]              ; current count

    ; Suffix: </s> (ID 2) <|assistant|> (ID 8)
    mov     dword [r13 + rcx*4 + 0], SAR_TOK_EOS
    mov     dword [r13 + rcx*4 + 4], SAR_TOK_ASSISTANT
    add     rcx, 2
    mov     rax, rcx
    jmp     .done

.ret_zero:
    xor     eax, eax
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    sub     r8, rdx                     ; byte length
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

section .rodata
align 4
f_neg_inf:  dd -1.0e30
f_neg_chk:  dd -1.0e29

section .bss
alignb 64
tok_norm_buf: resb TOK_MAX_NORM_BYTES
alignb 64
tok_dp_score: resd TOK_MAX_NORM_BYTES + 1
alignb 64
tok_dp_prev:  resd TOK_MAX_NORM_BYTES + 1
alignb 64
tok_dp_tok:   resd TOK_MAX_NORM_BYTES + 1
alignb 64
tok_bt_buf:   resd TOK_MAX_NORM_BYTES
