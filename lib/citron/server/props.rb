require_relative '../build'

module Citron
  class Server
    # Names of what this server can do beyond llama-server's API, for clients
    # to look up in /props. Each part of the server adds its own.
    def self.features = @features ||= []

    # What the server is and offers: /props, /slots and the passes it runs.
    module Props
      private

      def properties
        store = cache_store
        {role: 'model', model_alias: @name, model_path: File.basename(@model.path), total_slots: @scheduler.slots,
         queue: {depth: @scheduler.depth, queued: @scheduler.queued},
         loop: loop_properties,
         replicas: replicas.map { |r| r.to_h.merge(processing: @scheduler.active(r.index)) },
         modalities: {vision: !!@images, audio: false, video: false},
         chat_template: @model.metadata['tokenizer.chat_template'],
         chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
         default_generation_settings: {n_ctx: @capacity, params: {reasoning_effort: @reasoning, seed: @seed || -1,
           n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
           top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
           presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}},
         citron: {features: Server.features + (@guided_output ? ['guided_output'] : []), config: @config&.fetch(:values), config_given: @config&.fetch(:given),
                  plan: @plan, build: BUILD}.compact,
         **(store ? {prompt_cache: store.stats.to_h(store.occupancy)} : {})}
      end

      def slots
        queued = @scheduler.queued
        id = -1
        replicas.zip(slot_lists).flat_map do |replica, list|
          list.map do |slot|
            {id: id += 1, is_processing: slot[:busy] || !!slot[:assigned], n_ctx: replica.capacity || @capacity, n_queued: queued, gpu: replica.gpu_index,
             n_tokens: slot[:tokens].to_i, **slot.slice(:key, :request).compact}
          end
        end
      end

      # The loop_passes that requests may name. A server without
      # --loop-on-request runs every request the same way.
      def loop_passes
        return [1] unless @looped
        @loop_context ? [1, Qwen4Verifier::LOOPS] : [Qwen4Verifier::LOOPS]
      end

      def loop_properties
        return {passes: loop_passes} unless @looped
        return {passes: loop_passes, slots: @scheduler.slots, n_ctx: @capacity} unless @loop_context
        queued = router.loops_queued
        {passes: loop_passes, slots: router.loop_slots, busy: router.looping - queued, queued: queued, n_ctx: @loop_context,
         prefill_batch: Qwen4PromptGraph::LOOP_BATCH}
      end
    end
  end
end
