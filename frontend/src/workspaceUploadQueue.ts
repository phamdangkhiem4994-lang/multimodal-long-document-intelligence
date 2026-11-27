export interface QueuedPDF {
  id: string;
  file: File;
  accepted?: boolean;
  error?: string;
  restart?: boolean;
}

export function uploadRequestId() {
  return crypto.randomUUID().replaceAll('-', '');
}

function openQueue(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('mldi-workspace-uploads', 1);
    request.onupgradeneeded = () => request.result.createObjectStore('queues');
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export async function readQueue(scope: string): Promise<QueuedPDF[]> {
  const db = await openQueue();
  try {
    return await new Promise((resolve, reject) => {
      const request = db.transaction('queues').objectStore('queues').get(scope);
      request.onsuccess = () => resolve(request.result || []);
      request.onerror = () => reject(request.error);
    });
  } finally {db.close();}
}

export async function writeQueue(scope: string, queue: QueuedPDF[]): Promise<void> {
  const db = await openQueue();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = db.transaction('queues', 'readwrite');
      const store = transaction.objectStore('queues');
      if (queue.length) store.put(queue, scope);
      else store.delete(scope);
      transaction.oncomplete = () => resolve();
      transaction.onabort = () => reject(transaction.error || new Error('Không lưu được hàng đợi PDF.'));
      transaction.onerror = () => reject(transaction.error);
    });
  } finally {db.close();}
}
