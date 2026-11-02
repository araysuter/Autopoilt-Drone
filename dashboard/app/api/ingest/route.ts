import { env } from 'cloudflare:workers';
import { ingestSchema } from '../../../lib/validation';
export const dynamic = 'force-dynamic';
// The owner-private Sites dispatch authenticates every request, including service access.
// No CORS is allowed; browser writes must also be same-origin.
export async function POST(request:Request) {
 const db=env.DB;if(!db)return Response.json({error:'Storage unavailable'},{status:503});
 const origin=request.headers.get('origin');
 if(origin && origin!==new URL(request.url).origin) return Response.json({error:'Forbidden origin'},{status:403});
 if(!request.headers.get('content-type')?.includes('application/json')) return Response.json({error:'JSON required'},{status:415});
 const reader=request.body?.getReader(); let size=0;const chunks:Uint8Array[]=[];
 if(!reader)return Response.json({error:'Body required'},{status:400});
 while(true){const {done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>131072){await reader.cancel();return Response.json({error:'Payload too large'},{status:413});}chunks.push(value);}
 const body=new Uint8Array(size);let offset=0;for(const chunk of chunks){body.set(chunk,offset);offset+=chunk.length;}
 let parsed;try{parsed=ingestSchema.safeParse(JSON.parse(new TextDecoder().decode(body)));}catch{return Response.json({error:'Invalid JSON'},{status:400});}
 if(!parsed.success)return Response.json({error:'Invalid metrics schema'},{status:400});
 const {run,metrics}=parsed.data;
 const statements=[db.prepare('INSERT INTO runs(id,payload,updated_at,revision) VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload,updated_at=excluded.updated_at,revision=excluded.revision WHERE excluded.revision >= runs.revision').bind(run.id,JSON.stringify(run),Date.now(),run.revision)];
 for(const metric of metrics)statements.push(db.prepare('INSERT INTO metrics(id,run_id,epoch,payload) SELECT ?,?,?,? WHERE EXISTS(SELECT 1 FROM runs WHERE id=? AND revision<=?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload WHERE EXISTS(SELECT 1 FROM runs WHERE id=? AND revision<=?)').bind(`${run.id}:${metric.epoch}`,run.id,metric.epoch,JSON.stringify(metric),run.id,run.revision,run.id,run.revision));
 await db.batch(statements);
 return Response.json({ok:true,accepted:metrics.length},{headers:{'Cache-Control':'no-store'}});
}
