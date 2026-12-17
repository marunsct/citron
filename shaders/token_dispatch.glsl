// Stateful workgroups advance their own convolution or delta state in order.
// DISTINCT_ROWS: rows belong to different sequences (batched decode across
// slots), so equal positions on adjacent rows are not a repeated prompt row.
// Independent operations use one dispatch dimension for prompt positions.
void main() {
#ifdef PROMPT
    token = gl_WorkGroupID.y;
    if (schedule.serial_tokens > 0) {
        for (token = 0; token < schedule.serial_tokens; ++token) {
#ifdef STRIDED
            select_token();
#endif
#if defined(CHECK_PROMPT_POSITION) && !defined(DISTINCT_ROWS)
            if(token>0 && w[p.o]==w[p.o-1]) break;
#endif
            execute_token();
            memoryBarrierBuffer();
            barrier();
        }
        return;
    }
#ifdef STRIDED
    select_token();
#endif
#endif
    execute_token();
}
