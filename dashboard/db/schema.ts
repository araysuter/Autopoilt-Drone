import { sqliteTable, text, integer } from 'drizzle-orm/sqlite-core';
export const runs = sqliteTable('runs', {
  id: text('id').primaryKey(),
  payload: text('payload').notNull(),
  updatedAt: integer('updated_at').notNull(),
  revision: integer('revision').notNull(),
});
export const metrics = sqliteTable('metrics', {
  id: text('id').primaryKey(),
  runId: text('run_id').notNull(),
  epoch: integer('epoch').notNull(),
  payload: text('payload').notNull(),
});
