fetch('/chat', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ message: "show me necklaces" })
  })
  .then(response => response.json())
  .then(data => console.log('API Response:', data));