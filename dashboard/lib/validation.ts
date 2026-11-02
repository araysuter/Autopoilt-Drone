import { z } from 'zod';
const finite = z.number().finite().nonnegative().max(1e12);
const short = z.string().max(160);
const metric = z.object({epoch:z.number().int().min(1).max(1000000),train_mse:finite.optional(),eval_mse:finite.optional(),best_eval_mse:finite.optional(),epoch_seconds:finite.optional(),samples_per_second:finite.optional(),cumulative_wall_seconds:finite.optional(),device:short.optional(),cpu_threads:z.number().int().min(1).max(4096).optional()}).strict();
const evaluation = z.object({mode:z.enum(['normal','blank','shuffle','teacher']),episodes:z.number().int().min(1).max(1000000),success:z.number().min(0).max(1),collision:z.number().min(0).max(1),out_of_bounds:z.number().min(0).max(1),altitude_violation_steps:finite,simulation_time:finite,distance:finite}).strict();
export const ingestSchema = z.object({
 run:z.object({id:z.string().regex(/^[a-zA-Z0-9_-]{1,80}$/),label:short,kind:z.enum(['smoke','long','diagnostic']),role:z.enum(['student','teacher']),status:z.enum(['idle','running','completed','failed','stopped']),revision:z.number().int().min(0).max(Number.MAX_SAFE_INTEGER),planned_epochs:z.number().int().min(1).max(1000000).nullable(),device:short.nullable(),started_at:z.string().datetime({offset:true}).nullable(),observed_at:z.string().datetime({offset:true}),checkpoint:z.object({name:z.string().regex(/^[a-zA-Z0-9_.-]{1,100}$/),bytes:finite,modified_at:z.string().datetime({offset:true})}).nullable(),evaluations:z.array(evaluation).max(4),phase:short.optional(),parent_id:z.string().regex(/^[a-zA-Z0-9_-]{1,80}$/).optional(),evaluation_scope:z.enum(['development','heldout']).optional(),completed_epochs:z.number().int().min(0).max(1000000).optional(),elapsed_seconds:finite.optional()}).strict(),
 metrics:z.array(metric).max(100)
}).strict();
export type Run = z.infer<typeof ingestSchema>['run'];
export type Metric = z.infer<typeof metric>;
