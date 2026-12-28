// Background worker: runs the neural models one after another so that the page stays usable.
import {neural} from './models.js';
onmessage = async ({data: {job, ids, f, u}}) => { for (const id of ids) try { postMessage({job, id, r: await neural(id, f, u)}) } catch (e) { postMessage({job, id, err: String(e)}) } postMessage({job, end: 1}) };
