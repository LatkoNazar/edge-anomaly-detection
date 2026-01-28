import { useState, useEffect, useRef } from 'react';

export const useInspectionStream = (url) => {
    const [data, setData] = useState(null);
    const ws = useRef(null);

    useEffect(() => {
        ws.current = new WebSocket(url);
        ws.current.onmessage = (event) => setData(JSON.parse(event.data));
        return () => ws.current.close();
    }, [url]);

    const sendMessage = (msg) => {
        if (ws.current?.readyState === WebSocket.OPEN) {
            ws.current.send(msg);
        }
    };

    return { data, sendMessage };
};